#!/usr/bin/env python3
"""
Batch processing script for CRATe
Process multiple RNA-seq samples in parallel
"""

import glob
import os
import shutil
import sys
import traceback
import argparse
from pathlib import Path

# Import CRATe main pipeline
try:
    from run_crate import CRATE, log, warn, error
except ImportError:
    sys.path.insert(0, os.path.dirname(__file__))
    from run_crate import CRATE, log, warn, error

# Genome reference configurations.
# Methods human analyses use GRCh37; prefer --species human_grch37 for paper reproduction.
GENOME_REFS = {
    'human_grch38': {
        'fa': '/path/to/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa',
        'gtf': '/path/to/Homo_sapiens.GRCh38.108.gtf',
        'star': '/path/to/GRCh38_hg38_star_index',
    },
    'human_grch37': {
        'fa': '/path/to/Homo_sapiens.GRCh37.dna.primary_assembly.fa',
        'gtf': '/path/to/Homo_sapiens.GRCh37.87.gtf',
        'star': '/path/to/GRCh37_hg19_star_index',
    },
    'mouse_grcm39': {
        'fa': '/path/to/Mus_musculus.GRCm39.dna.primary_assembly.fa',
        'gtf': '/path/to/Mus_musculus.GRCm39.111.gtf',
        'star': '/path/to/GRCm39_mm39_star_index',
    },
    'rat_grcr8': {
        'fa': '/path/to/Rattus_norvegicus.GRCr8.dna_sm.toplevel.fa',
        'gtf': '/path/to/Rattus_norvegicus.GRCr8.114.gtf',
        'star': '/path/to/GRCr8_star_index',
    },
}


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='Batch processing for CRATe chimeric RNA detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Process all samples in a directory
  python batch_crate.py -i /data/fastq_files/ -o /data/results/ \\
                        --species human_grch37

  # Skip samples that already have results
  python batch_crate.py -i /data/fastq_files/ -o /data/results/ \\
                        --species human_grch37 --skip

  # Use custom genome references
  python batch_crate.py -i /data/fastq_files/ -o /data/results/ \\
                        --star /path/to/star_index \\
                        --genome /path/to/genome.fa \\
                        --gtf /path/to/annotation.gtf

  # Fast mode (only detect breakpoints)
  python batch_crate.py -i /data/fastq_files/ -o /data/results/ \\
                        --species human_grch37 --fast
        '''
    )
    
    # Input/Output
    parser.add_argument('-i', '--input', required=True,
                        help='Input directory containing FASTQ files')
    parser.add_argument('-o', '--output', required=True,
                        help='Output directory for results')
    
    # Genome references
    ref_group = parser.add_mutually_exclusive_group(required=True)
    ref_group.add_argument('--species', choices=GENOME_REFS.keys(),
                          help='Predefined species genome')
    ref_group.add_argument('--custom-refs', action='store_true',
                          help='Use custom genome references (requires --star, --genome, --gtf)')
    
    parser.add_argument('--star', help='STAR genome index directory')
    parser.add_argument('--genome', help='Reference genome FASTA file')
    parser.add_argument('--gtf', help='GTF annotation file')
    
    # Model and filtering
    parser.add_argument('--model', default='',
                        help='Path to CRATe model weights')
    parser.add_argument('--no-ml', action='store_true',
                        help='Disable ML-based filtering')
    
    # Processing options
    parser.add_argument('-t', '--threads', type=int, default=8,
                        help='Number of threads per sample (default: 8)')
    parser.add_argument('--skip', action='store_true',
                        help='Skip samples with existing results')
    parser.add_argument('--fast', action='store_true',
                        help='Fast mode (only detect breakpoints)')
    parser.add_argument('--wgs', action='store_true',
                        help='Process as WGS data (not RNA-seq)')
    parser.add_argument('--dutp', action='store_true',
                        help='dUTP mode for strand-specific sequencing')
    
    # Advanced options
    parser.add_argument('--redo-mid', action='store_true',
                        help='Redo intermediate results')
    parser.add_argument('--blacklist', default='',
                        help='Path to blacklist file')
    parser.add_argument('--protein-domain', default='',
                        help='Path to protein domain annotation')
    
    args = parser.parse_args()
    
    # Validate custom references
    if args.custom_refs:
        if not all([args.star, args.genome, args.gtf]):
            parser.error('--custom-refs requires --star, --genome, and --gtf')
    
    return args


def find_fastq_pairs(directory):
    """
    Find all FASTQ file pairs in a directory
    
    Returns:
        List of tuples: (sample_name, [R1_path, R2_path] or [R1_path])
    """
    samples = {}
    
    # Patterns to match
    patterns = [
        '*_1.fastq.gz', '*_1.fq.gz', '*_R1.fastq.gz', '*_R1.fq.gz',
        '*_1.fastq', '*_1.fq', '*_R1.fastq', '*_R1.fq'
    ]
    
    for pattern in patterns:
        for file1 in glob.glob(os.path.join(directory, '**', pattern), recursive=True):
            # Extract sample name
            basename = os.path.basename(file1)
            
            # Remove common suffixes
            for suffix in ['_1.fastq.gz', '_1.fq.gz', '_R1.fastq.gz', '_R1.fq.gz',
                          '_1.fastq', '_1.fq', '_R1.fastq', '_R1.fq']:
                if basename.endswith(suffix):
                    sample_name = basename[:-len(suffix)]
                    break
            
            # Look for R2
            dir_name = os.path.dirname(file1)
            file2 = None
            
            for suffix2 in ['_2.fastq.gz', '_2.fq.gz', '_R2.fastq.gz', '_R2.fq.gz',
                           '_2.fastq', '_2.fq', '_R2.fastq', '_R2.fq']:
                potential_file2 = os.path.join(dir_name, sample_name + suffix2)
                if os.path.exists(potential_file2):
                    file2 = potential_file2
                    break
            
            # Store sample
            if file2:
                samples[sample_name] = [file1, file2]
            else:
                samples[sample_name] = [file1]
    
    return [(name, files) for name, files in samples.items()]


def process_sample(sample_name, fastq_files, output_dir, args, genome_refs):
    """Process a single sample"""
    
    sample_output = os.path.join(output_dir, sample_name)
    
    # Check if already processed
    if args.skip:
        result_file = os.path.join(sample_output, 'chimeric_result.tsv')
        if os.path.exists(result_file):
            log(f"Skipping {sample_name}: results already exist")
            return True
    
    log(f"Processing sample: {sample_name}")
    log(f"  Input files: {fastq_files}")
    log(f"  Output directory: {sample_output}")
    
    try:
        CRATE(
            input_seq_dir=fastq_files,
            star_ref=genome_refs['star'],
            output_project_dir=sample_output,
            model_path=args.model,
            black_list=args.blacklist,
            protein_domain=args.protein_domain,
            ref_fa_dir=genome_refs['fa'],
            gtf_dir=genome_refs['gtf'],
            max_threads=args.threads,
            dutp=args.dutp,
            is_wgs=args.wgs,
            filter_ml_model=not args.no_ml,
            redo_mid=args.redo_mid,
            fast_mode=args.fast
        )
        
        log(f"Successfully processed: {sample_name}")
        return True
        
    except Exception as e:
        error(f"Error processing {sample_name}: {str(e)}")
        traceback.print_exc()
        
        # Save error log
        error_file = os.path.join(sample_output, 'error.log')
        os.makedirs(sample_output, exist_ok=True)
        with open(error_file, 'w') as f:
            f.write(f"Error processing {sample_name}\n")
            f.write(f"Error message: {str(e)}\n\n")
            f.write(traceback.format_exc())
        
        return False


def main():
    """Main batch processing function"""
    args = parse_args()
    
    # Print header
    print("=" * 80)
    print("CRATe Batch Processing")
    print("=" * 80)
    print()
    
    # Get genome references
    if args.species:
        genome_refs = GENOME_REFS[args.species]
        log(f"Using predefined genome: {args.species}")
    else:
        genome_refs = {
            'star': args.star,
            'fa': args.genome,
            'gtf': args.gtf
        }
        log("Using custom genome references")
    
    log(f"  STAR index: {genome_refs['star']}")
    log(f"  Genome FASTA: {genome_refs['fa']}")
    log(f"  GTF annotation: {genome_refs['gtf']}")
    print()
    
    # Find FASTQ files
    log(f"Scanning directory: {args.input}")
    samples = find_fastq_pairs(args.input)
    
    if not samples:
        error("No FASTQ files found in input directory")
        return 1
    
    log(f"Found {len(samples)} samples to process")
    print()
    
    # Process each sample
    success_count = 0
    failed_count = 0
    
    for sample_name, fastq_files in samples:
        print("=" * 80)
        print(f"Sample {success_count + failed_count + 1}/{len(samples)}: {sample_name}")
        print("=" * 80)
        
        success = process_sample(sample_name, fastq_files, args.output, args, genome_refs)
        
        if success:
            success_count += 1
        else:
            failed_count += 1
        
        print()
    
    # Summary
    print("=" * 80)
    print("Batch Processing Summary")
    print("=" * 80)
    print(f"Total samples: {len(samples)}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {failed_count}")
    print()
    
    if failed_count > 0:
        print("Failed samples:")
        for sample_name, _ in samples:
            error_file = os.path.join(args.output, sample_name, 'error.log')
            if os.path.exists(error_file):
                print(f"  - {sample_name} (see {error_file})")
    
    return 0 if failed_count == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
