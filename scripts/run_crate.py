#!/usr/bin/env python3
"""
CRATe: Chimeric RNAs of All Types
End-to-end nomination and chimGrinder filtering for chimeric RNAs from RNA-seq.
"""

import subprocess
import sys
import os

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _SCRIPTS_DIR)

import pysam
import time
import numpy as np
import torch

try:
    from models.chimgrinder import load_chimgrinder as load_pretrained_model
    import crate_core as func
except ImportError as exc:
    print(f"Error: Cannot import required modules ({exc}).")
    print("Need models/chimgrinder.py and scripts/crate_core.py.")
    sys.exit(1)

# Suppress pysam warnings
save = pysam.set_verbosity(0)

# Color constants for logging
GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[0;33m'
NC = '\033[0m'  # No Color

def log(message):
    """Output timestamped log message"""
    print(f"{GREEN}[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}{NC}")

def warn(message):
    """Output warning message"""
    print(f"{YELLOW}[{time.strftime('%Y-%m-%d %H:%M:%S')}] WARNING: {message}{NC}")

def error(message):
    """Output error message"""
    print(f"{RED}[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {message}{NC}")


def split_file(file_path, n):
    """Split a file into n parts for parallel processing"""
    with open(file_path, 'r') as file:
        lines = file.readlines()

    total_lines = len(lines)
    lines_per_file = total_lines // n

    for i in range(n):
        start_idx = i * lines_per_file
        end_idx = start_idx + lines_per_file if i < n - 1 else total_lines

        base_name = os.path.basename(file_path).split('.')[0]
        dir_name = os.path.join(os.path.dirname(file_path), base_name)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
        file_name = os.path.join(dir_name, f'part_{i}.txt')

        with open(file_name, 'w') as part_file:
            part_file.writelines(lines[start_idx:end_idx])

    return [f'{dir_name}/part_{i}.txt' for i in range(n)]


def multi_rpkm(in_bed, reads_per_gene, gene_pos_dir, bam_dir, out_depth_txt, 
               dutp, threads, re_do=False):
    """Calculate RPKM values with multi-threading support"""
    if os.path.exists(out_depth_txt) and not re_do:
        log(f"{out_depth_txt} already exists, skip")
        return
    
    time1 = time.time()
    log("Counting gene expression...")
    
    # Get total reads count
    output = subprocess.getoutput(f"samtools idxstats {bam_dir}")
    total_reads = 1
    for line in output.splitlines():
        fields = line.split('\t')
        if len(fields) >= 3:
            read_count = int(fields[2])
            total_reads += read_count
    
    # Calculate gene RPKM
    gene_out = os.path.join(os.path.dirname(out_depth_txt), f'gene_rpkm_raw.txt')
    func.calculate_rpkm_star(reads_per_gene, gene_pos_dir, gene_out, total_read=total_reads)
    
    if threads > 1:
        bed_list = split_file(in_bed, threads)
        arg_list = []
        res_list = [gene_out]
        base_name = os.path.basename(out_depth_txt).split('.')[0]
        dir_name = os.path.join(os.path.dirname(out_depth_txt), base_name)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
        
        for bed, idx in zip(bed_list, range(len(bed_list))):
            res_name = os.path.join(dir_name, f'part_{idx}_rpkm.txt')
            arg_list.append((bed, bam_dir, res_name, total_reads, dutp,))
            res_list.append(res_name)
        
        funs = func.calculate_rpkm
        func.run_in_parallel([funs] * len(arg_list), arg_list, len(arg_list))
        
        # Merge results
        with open(out_depth_txt, 'w') as outfile:
            for file in res_list:
                with open(file, 'r') as infile:
                    outfile.write(infile.read())
    else:
        func.calculate_rpkm(in_bed, bam_dir, out_depth_txt, total_reads, dutp=dutp)
    
    time2 = time.time()
    log(f"RPKM calculation done ({time2-time1:.2f}s)")


def CRATE(input_seq_dir, star_ref, output_project_dir, model_path="", 
          black_list="", protein_domain='', ref_fa_dir="", gtf_dir="", 
          max_threads=100, dutp=False, is_wgs=False, filter_ml_model=True,
          redo_mid=False, fast_mode=False):
    """
    Main CRATe pipeline for chimeric RNA detection
    
    Args:
        input_seq_dir: List of input FASTQ files [R1] or [R1, R2]
        star_ref: Path to STAR genome index directory
        output_project_dir: Output directory for results
        model_path: Path to CRATe model weights (.pt file)
        black_list: Path to blacklist file (optional)
        protein_domain: Path to protein domain annotation (optional)
        ref_fa_dir: Path to reference genome FASTA
        gtf_dir: Path to GTF annotation file
        max_threads: Maximum number of threads to use
        dutp: dUTP mode for strand-specific sequencing
        is_wgs: Whether input is WGS data
        filter_ml_model: Whether to use ML model for filtering
        redo_mid: Redo intermediate results
        fast_mode: Fast mode (only detect breakpoints)
    """
    
    if not os.path.exists(output_project_dir):
        os.makedirs(output_project_dir, exist_ok=True)

    global_time1 = time.time()
    
    # Setup directories
    temp_file_dir = os.path.join(output_project_dir, "tempfiles")
    firstmap_dir = os.path.join(output_project_dir, "firstmap")
    
    un_read_dir = [
        os.path.join(firstmap_dir, 'Unmapped.out.mate1'),
        os.path.join(firstmap_dir, 'Unmapped.out.mate2')
    ]
    
    is_zip = True if input_seq_dir[0][-3:] == '.gz' else False
    is_single = True if len(input_seq_dir) == 1 else False
    
    log("Paired-end mode" if not is_single else "Single-end mode")
    
    if is_single:
        un_read_dir = [un_read_dir[0]]
    
    gene_index_data = None
    
    # Create directories
    if not os.path.exists(temp_file_dir):
        os.makedirs(temp_file_dir, exist_ok=True)
    if not os.path.exists(firstmap_dir):
        os.makedirs(firstmap_dir, exist_ok=True)
    
    # Define file paths
    first_bam_dir = os.path.join(firstmap_dir, "Aligned.sortedByCoord.out.bam")
    chimeric_sam = os.path.join(firstmap_dir, "Chimeric.out.sam")
    out_anno_sam = os.path.join(firstmap_dir, "Chimeric.anno.sam")
    inter_genic_dir = os.path.join(firstmap_dir, 'inter_genic_loci.txt')
    reads_per_gene = os.path.join(firstmap_dir, "ReadsPerGene.out.tab")
    log_dir = os.path.join(firstmap_dir, "Log.final.out")
    
    fusion_support_dir = os.path.join(temp_file_dir, "fusion_support.txt")
    gene_pos_dir = os.path.join(temp_file_dir, "gene_pos.txt")
    inter_gene_pos_dir = os.path.join(temp_file_dir, "inter_gene_pos.txt")
    gene_bed_dir = os.path.join(temp_file_dir, "exon.bed")
    out_rpkm = os.path.join(temp_file_dir, "exon_rpkm.txt")
    out_score = os.path.join(temp_file_dir, "fusion_score.txt")
    out_homo_feat = os.path.join(temp_file_dir, "homo_feat.txt")
    fusion_read = os.path.join(temp_file_dir, "fusion_read.txt")
    out_mid_dist = os.path.join(temp_file_dir, "mid_res.txt")
    out_predict_dist = os.path.join(temp_file_dir, "predict.txt")
    all_un_filt_dir = os.path.join(temp_file_dir, "chimeric_result_no_filter.tsv")
    all_filtered_dir = os.path.join(output_project_dir, "chimeric_result")
    
    cutoff = 2
    
    # Step 1: Alignment and initial processing
    if not os.path.exists(out_mid_dist) or redo_mid:
        try:
            size = os.path.getsize(out_anno_sam)
        except Exception:
            size = 0
        
        if not (os.path.exists(out_anno_sam) and size != 0):
            log("Step 1: Mapping reads to reference genome")
            func.star_junction_map(
                input_seq_dir, star_ref, firstmap_dir, '',
                gzip=is_zip, out_unmap_fastx=False,
                threads=150 if max_threads >= 300 else max_threads,
                sep=True, dna=is_wgs
            )
            cutoff, length_seq = func.calculate_cutoff(log_dir)
            
            # Save parameters
            with open(os.path.join(output_project_dir, 'parameters.txt'), 'w') as file:
                file.write(f"Input sequences: {input_seq_dir}\n")
                file.write(f"STAR reference: {star_ref}\n")
                file.write(f"GTF file: {gtf_dir}\n")
                file.write(f"Genome FASTA: {ref_fa_dir}\n")
                file.write(f"Max threads: {max_threads}\n")
                file.write(f"Sequence length: {length_seq}\n")
                file.write(f"Support cutoff: {cutoff}\n")
                file.write(f"Model: CRATe foundation model\n")
            
            if gene_index_data is None:
                gene_index_data = func.build_gene_index(gtf_dir)
            
            func.anno_samfile(
                chimeric_sam, out_anno_sam, inter_genic_dir, gtf_dir,
                gene_index_data=gene_index_data, redo=False
            )
        else:
            log("Chimeric reads already exist, skipping mapping")
        
        # Step 2: Pre-processing
        log("Step 2: Pre-processing annotations")
        func.get_gene_pos_bed(
            gtf_dir, inter_genic_dir, gene_pos_dir,
            inter_gene_pos_dir, gene_bed_dir, redo=False
        )
        
        multi_rpkm(
            gene_bed_dir, reads_per_gene, gene_pos_dir,
            first_bam_dir, out_rpkm, dutp=dutp, threads=max_threads
        )
        
        func.fusion_support_junction(
            out_anno_sam, inter_gene_pos_dir, fusion_support_dir,
            'gene_index_data', redo=False
        )
        
        if fast_mode:
            log('CRATe fast mode completed')
            return
        
        # Step 3: Calculate features
        log("Step 3: Calculating fusion features")
        func.scoring_fusions(
            fusion_support_dir, inter_gene_pos_dir, out_rpkm,
            out_anno_sam, out_score, redo=False
        )
        
        func.get_pattern(out_score, ref_fa_dir, out_homo_feat, redo=False)
        
        func.find_distribution(
            fusion_support_dir, inter_gene_pos_dir, out_rpkm,
            out_anno_sam, out_homo_feat, fusion_read,
            out_mid_dist, redo=redo_mid
        )
        
        func.pass_gene_res(out_mid_dist, out_predict_dist, redo=redo_mid)
    else:
        log("Chimeric candidates already exist, skipping preprocessing")
    
    # Step 4: Statistical filtering
    log("Step 4: Statistical filtering")
    filter_successful = func.calc_filter(
        out_predict_dist, all_un_filt_dir, out_rpkm, black_list, redo=True
    )
    
    if not filter_successful:
        log("No fusion events detected after filtering")
        with open(os.path.join(output_project_dir, 'No_fusion_events.txt'), 'w') as f:
            f.write("# No fusion events detected in the analysis.\n")
        return
    
    # Step 5: ML-based filtering
    if filter_ml_model:
        log("Step 5: ML-based filtering with CRATe foundation model")
        
        # Set default model path if not provided
        if not model_path:
            model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "models", "chimgrinder_finetuned_best.pt"
            )
        
        try:
            un_filt_size = os.path.getsize(all_un_filt_dir)
        except Exception:
            un_filt_size = 0
        
        if un_filt_size != 0:
            log(f"Loading model from: {model_path}")
            predict_output = os.path.join(temp_file_dir, "prediction_results.txt")
            
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                model = load_pretrained_model(model_path, device=device, download=True)
                log(f"Model loaded successfully on {device}")
                
                func.predict_with_crate_model(
                    all_un_filt_dir, model, predict_output, device=device
                )
            except Exception as e:
                error(f"Error during ML prediction: {str(e)}")
                predict_output = all_un_filt_dir
        else:
            log("No fusion events detected, skipping ML prediction")
            predict_output = all_un_filt_dir
    else:
        predict_output = all_un_filt_dir
    
    # Step 6: Finalize results
    log("Step 6: Finalizing results")
    if cutoff == 2:
        try:
            cutoff, length_seq = func.calculate_cutoff(log_dir)
        except Exception:
            pass
    
    func.finalize_res(
        predict_output, (gene_pos_dir, inter_gene_pos_dir),
        all_filtered_dir, gtf_dir, cutoff, protein_domain, redo=True
    )
    
    global_time2 = time.time()
    log(f"CRATe pipeline completed successfully in {global_time2-global_time1:.2f}s")
    log(f"Results saved to: {all_filtered_dir}.tsv")


def main():
    """Command-line interface for CRATe"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='CRATe: chimeric RNA detection from RNA-seq',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python scripts/run_crate.py -i sample_R1.fq.gz sample_R2.fq.gz \\
      -r /path/to/STAR_index -g /path/to/genome.fa \\
      --gtf /path/to/annotation.gtf -o results/sample1

  python scripts/run_crate.py -i sample.fq.gz \\
      -r /path/to/STAR_index -g /path/to/genome.fa \\
      --gtf /path/to/annotation.gtf -o results/sample1
        '''
    )
    
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='Input FASTQ file(s): R1 or R1 R2 for paired-end')
    parser.add_argument('-r', '--star-ref', required=True,
                        help='Path to STAR genome index directory')
    parser.add_argument('-g', '--genome', required=True,
                        help='Path to reference genome FASTA file')
    parser.add_argument('--gtf', required=True,
                        help='Path to GTF annotation file')
    parser.add_argument('-o', '--output', required=True,
                        help='Output directory')
    parser.add_argument('--model', default='',
                        help='Path to chimGrinder fine-tuned weights (default: models/chimgrinder_finetuned_best.pt)')
    parser.add_argument('--blacklist', default='',
                        help='Path to blacklist file')
    parser.add_argument('--protein-domain', default='',
                        help='Path to protein domain annotation (GFF3)')
    parser.add_argument('-t', '--threads', type=int, default=8,
                        help='Number of threads to use (default: 8)')
    parser.add_argument('--dutp', action='store_true',
                        help='Enable dUTP mode for strand-specific sequencing')
    parser.add_argument('--wgs', action='store_true',
                        help='Input is WGS data (not RNA-seq)')
    parser.add_argument('--no-ml', action='store_true',
                        help='Disable ML-based filtering')
    parser.add_argument('--redo-mid', action='store_true',
                        help='Redo intermediate results')
    parser.add_argument('--fast', action='store_true',
                        help='Fast mode (only detect breakpoints)')
    
    args = parser.parse_args()
    
    # Print header
    print("=" * 80)
    print("CRATe")
    print("=" * 80)
    print()
    
    # Run CRATe
    CRATE(
        input_seq_dir=args.input,
        star_ref=args.star_ref,
        output_project_dir=args.output,
        model_path=args.model,
        black_list=args.blacklist,
        protein_domain=args.protein_domain,
        ref_fa_dir=args.genome,
        gtf_dir=args.gtf,
        max_threads=args.threads,
        dutp=args.dutp,
        is_wgs=args.wgs,
        filter_ml_model=not args.no_ml,
        redo_mid=args.redo_mid,
        fast_mode=args.fast
    )


if __name__ == '__main__':
    main()
