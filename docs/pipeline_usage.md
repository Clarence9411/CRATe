# CRATe Pipeline Usage Guide

## Overview

CRATe provides an end-to-end pipeline for detecting chimeric RNAs from RNA-seq data. The pipeline consists of:

1. **run_crate.py** - Main pipeline for processing single samples
2. **batch_crate.py** - Batch processing multiple samples
3. **crate_core.py** - Core functions and utilities

## Quick Start

### Single Sample Analysis

```bash
python scripts/run_crate.py \
    -i sample_R1.fastq.gz sample_R2.fastq.gz \
    -r /path/to/star_index \
    -g /path/to/genome.fa \
    --gtf /path/to/annotation.gtf \
    -o output_directory
```

### Batch Processing

```bash
python scripts/batch_crate.py \
    -i /path/to/fastq_directory/ \
    -o /path/to/results/ \
    --species human_grch37
```

## Detailed Usage

### 1. run_crate.py - Single Sample Pipeline

#### Basic Usage

**Paired-end RNA-seq:**
```bash
python scripts/run_crate.py \
    -i sample_R1.fq.gz sample_R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1
```

**Single-end RNA-seq:**
```bash
python scripts/run_crate.py \
    -i sample.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1
```

#### Advanced Options

**Using custom model:**
```bash
python scripts/run_crate.py \
    -i R1.fq.gz R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1 \
    --model /path/to/custom_model.pt
```

**Strand-specific sequencing (dUTP):**
```bash
python scripts/run_crate.py \
    -i R1.fq.gz R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1 \
    --dutp
```

**Fast mode (breakpoint detection only):**
```bash
python scripts/run_crate.py \
    -i R1.fq.gz R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1 \
    --fast
```

**Skip ML filtering:**
```bash
python scripts/run_crate.py \
    -i R1.fq.gz R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/sample1 \
    --no-ml
```

#### Command-Line Options

| Option | Description |
|--------|-------------|
| `-i, --input` | Input FASTQ file(s): R1 or R1 R2 for paired-end |
| `-r, --star-ref` | Path to STAR genome index directory |
| `-g, --genome` | Path to reference genome FASTA file |
| `--gtf` | Path to GTF annotation file |
| `-o, --output` | Output directory |
| `--model` | Path to chimGrinder fine-tuned weights (default: models/chimgrinder_finetuned_best.pt) |
| `--blacklist` | Path to blacklist file |
| `--protein-domain` | Path to protein domain annotation (GFF3) |
| `-t, --threads` | Number of threads (default: 8) |
| `--dutp` | Enable dUTP mode for strand-specific sequencing |
| `--wgs` | Input is WGS data (not RNA-seq) |
| `--no-ml` | Disable ML-based filtering |
| `--redo-mid` | Redo intermediate results |
| `--fast` | Fast mode (only detect breakpoints) |

### 2. batch_crate.py - Batch Processing

#### Basic Usage

**Process all samples in a directory:**
```bash
python scripts/batch_crate.py \
    -i /data/rnaseq/fastq/ \
    -o /data/rnaseq/results/ \
    --species human_grch37
```

**Skip already processed samples:**
```bash
python scripts/batch_crate.py \
    -i /data/rnaseq/fastq/ \
    -o /data/rnaseq/results/ \
    --species human_grch37 \
    --skip
```

#### Predefined Species

Available species configurations:
- `human_grch38` - Human GRCh38/hg38
- `human_grch37` - Human GRCh37/hg19
- `mouse_grcm39` - Mouse GRCm39/mm39
- `rat_grcr8` - Rat GRCr8

#### Custom Genome References

```bash
python scripts/batch_crate.py \
    -i /data/fastq/ \
    -o /data/results/ \
    --custom-refs \
    --star /path/to/star_index \
    --genome /path/to/genome.fa \
    --gtf /path/to/annotation.gtf
```

#### Command-Line Options

| Option | Description |
|--------|-------------|
| `-i, --input` | Input directory containing FASTQ files |
| `-o, --output` | Output directory for results |
| `--species` | Predefined species genome |
| `--custom-refs` | Use custom genome references |
| `--star` | STAR genome index directory (with --custom-refs) |
| `--genome` | Reference genome FASTA (with --custom-refs) |
| `--gtf` | GTF annotation file (with --custom-refs) |
| `--model` | Path to CRATe model weights |
| `--no-ml` | Disable ML-based filtering |
| `-t, --threads` | Threads per sample (default: 8) |
| `--skip` | Skip samples with existing results |
| `--fast` | Fast mode (only detect breakpoints) |
| `--wgs` | Process as WGS data |
| `--dutp` | dUTP mode for strand-specific sequencing |

### 3. Input File Organization

CRATe expects FASTQ files to follow standard naming conventions:

**Supported patterns:**
- `sample_1.fastq.gz` and `sample_2.fastq.gz`
- `sample_R1.fastq.gz` and `sample_R2.fastq.gz`
- `sample_1.fq.gz` and `sample_2.fq.gz`
- `sample_R1.fq.gz` and `sample_R2.fq.gz`
- Uncompressed versions (`.fastq`, `.fq`)

**Example directory structure:**
```
fastq_directory/
├── sample1_R1.fastq.gz
├── sample1_R2.fastq.gz
├── sample2_R1.fastq.gz
├── sample2_R2.fastq.gz
└── sample3_R1.fastq.gz
    sample3_R2.fastq.gz
```

## Output Files

Each sample generates the following outputs:

```
output_directory/
├── chimeric_result.tsv          # Final chimeric junction results
├── chimeric_result.canonical.tsv # Canonical (annotated) fusions
├── parameters.txt                # Analysis parameters
├── firstmap/                     # STAR alignment outputs
│   ├── Aligned.sortedByCoord.out.bam
│   ├── Chimeric.out.sam
│   ├── Chimeric.anno.sam
│   └── Log.final.out
└── tempfiles/                    # Intermediate files
    ├── fusion_support.txt
    ├── fusion_score.txt
    ├── mid_res.txt
    ├── prediction_results.txt
    └── chimeric_result_no_filter.tsv
```

### Key Output Files

**chimeric_result.tsv** - Main results file containing:
- Gene pairs
- Chromosome and position information
- Junction sequences
- Support reads count
- ML prediction scores (if enabled)
- Annotation information

**chimeric_result.canonical.tsv** - Subset of canonical fusions:
- Known fusion genes
- High-confidence predictions
- Annotated with protein domains

## Pipeline Steps

The CRATe pipeline consists of 6 main steps:

1. **Alignment**: Map reads to reference genome using STAR
2. **Pre-processing**: Annotate chimeric reads with gene information
3. **Feature Calculation**: Calculate fusion features (RPKM, junction patterns, etc.)
4. **Statistical Filtering**: Filter by support reads, RPKM, and other statistics
5. **ML Filtering**: Apply foundation model to distinguish authentic junctions
6. **Finalization**: Generate final results with annotations

## Performance Considerations

### Memory Requirements

- **Genome indexing**: ~30GB RAM (one-time, or use pre-built index)
- **Alignment**: ~30GB RAM
- **ML prediction**: 4-8GB RAM (CPU) or 2-4GB VRAM (GPU)

### Processing Time

Typical processing time for a 50M read pair sample:

- Alignment: 20-30 minutes (8 threads)
- Feature calculation: 10-15 minutes
- ML prediction: 2-5 minutes (GPU) or 10-20 minutes (CPU)
- **Total**: ~40-60 minutes per sample

### Parallelization

**Single sample:**
- Use `-t` to set number of threads (recommended: 8-16)

**Batch processing:**
- Samples are processed sequentially
- Each sample uses specified threads
- For true parallel processing, submit multiple batch jobs

## Troubleshooting

### Common Issues

**1. STAR index not found**
```
Error: STAR index not found at /path/to/index
```
**Solution**: Build STAR index or provide correct path

**2. Model weights not found**
```
Warning: Model file not found: /path/to/model.pt
```
**Solution**: Download model weights or provide correct path

**3. Out of memory during alignment**
```
Error: STAR ran out of memory
```
**Solution**: Reduce `--threads` or use machine with more RAM

**4. No fusion events detected**
```
No fusion events detected after filtering
```
**Solution**: Check input quality, try `--no-ml` to see unfiltered results

### Getting Help

For additional help:
1. Check the main [README.md](../README.md)
2. See [docs/usage.md](../docs/usage.md) for detailed documentation
3. Open an issue on GitHub

## Examples

### Example 1: Basic Analysis

```bash
# Download example data (if available)
wget http://example.com/sample_data.tar.gz
tar -xzf sample_data.tar.gz

# Run CRATe
python scripts/run_crate.py \
    -i sample_data/R1.fq.gz sample_data/R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/example1

# Check results
ls results/example1/chimeric_result.tsv
```

### Example 2: Batch Processing Multiple Samples

```bash
# Organize your FASTQ files
mkdir -p input_data
cp sample1_R1.fq.gz sample1_R2.fq.gz input_data/
cp sample2_R1.fq.gz sample2_R2.fq.gz input_data/
cp sample3_R1.fq.gz sample3_R2.fq.gz input_data/

# Run batch processing
python scripts/batch_crate.py \
    -i input_data/ \
    -o batch_results/ \
    --species human_grch37 \
    -t 8

# Results will be in:
# batch_results/sample1/chimeric_result.tsv
# batch_results/sample2/chimeric_result.tsv
# batch_results/sample3/chimeric_result.tsv
```

### Example 3: Custom Model and Parameters

```bash
python scripts/run_crate.py \
    -i R1.fq.gz R2.fq.gz \
    -r /data/star_index/hg19 \
    -g /data/genome/hg19.fa \
    --gtf /data/annotation/gencode.v19.gtf \
    -o results/custom \
    --model /path/to/my_finetuned_model.pt \
    --blacklist /data/blacklist.tsv \
    --protein-domain /data/protein_domains.gff3 \
    -t 16 \
    --dutp
```
