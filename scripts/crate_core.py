
import gzip
import multiprocessing
import subprocess
import os
import codecs
import torch
import pandas as pd
import pysam
from collections import defaultdict
from tqdm import tqdm
import math
import sys
import time
import numpy as np
from torch.utils.data import DataLoader, Dataset
import traceback
import CRATE as ct
# 定义颜色常量
GREEN = '\033[0;32m'
RED = '\033[0;31m'
NC = '\033[0m'  # No Color

def log(message):
    """输出带时间戳的日志信息"""
    print(f"{GREEN}[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}{NC}")

def error(message):
    """输出错误信息"""
    print(f"{RED}[{time.strftime('%Y-%m-%d %H:%M:%S')}] warning: {message}{NC}")

def reverse_complement(str):
    return str[::-1].replace('A', 't').replace('T', 'a').replace('G', 'c').replace('C', 'g').upper()


def star_junction_map(in_fq, genome_lib_dir, output_dir, out_bam_name='', min_score_filter=0.66, gzip=True,
                      strand=False, out_unmap_fastx=False, threads=200, sep=False, dna=False):
    """
    CAT cat_star
    调用nvidia STAR aligner, 1G数据耗时大约10分钟,默认参数： --score-gap 1 --num-threads 8 --align-ends-type EndToEnd
    :param threads:
    :param min_score_filter: 归一化后的最小匹配比例(平均reads长度下map数量)
    :param in_fq: --in-fq 输入的测序数据, 字符串以空格隔开
    :param genome_lib_dir: -genome-lib-dir STAR生成的索引，注意--sdb-overhang应为测序数据长度-1，nv4.0.1对应STAR2.7.2a
    :param output_dir: --output-dir 所有中间结果的文件夹
    :param out_bam_name: --out-bam 输出的bam文件名
    :param out_unmap_fastx: 是否将unmap 序列单独写入fastx文件
    :param gzip:  输入文件为gz格式
    :return: null
    """
    if not out_bam_name == '':
        bam_dir = os.path.join(os.path.dirname(str(output_dir)), out_bam_name)
    else:
        bam_dir = os.path.join(output_dir, "Aligned.sortedByCoord.out.bam")#Chimeric.out.sam
    try:
        size = os.path.getsize(bam_dir)
    except Exception:
        size =0
    if not os.path.exists(bam_dir) or size == 0:
        fq_str = ' '.join(in_fq)
        out_dir = str(output_dir) if str(output_dir)[-1] == '/' else str(output_dir) + '/'
        os_str = f'STAR --runThreadN {threads} ' + \
                 f'--genomeDir {str(genome_lib_dir)} ' + \
                 f'--readFilesIn {fq_str} ' + \
                 f'--outFileNamePrefix {out_dir} ' + \
                 f'--genomeLoad NoSharedMemory ' + \
                 f'--limitBAMsortRAM 412440334080 ' + \
                 f'--outSAMtype BAM SortedByCoordinate ' + \
                 f'--outBAMcompression 0 ' + \
                 f'--outFilterMultimapNmax 20  ' + \
                 f'--alignSplicedMateMapLminOverLmate 0.5 ' + \
                 f'--alignSJstitchMismatchNmax 5 -1 5 5 ' + \
                 f'--chimSegmentMin 10 ' + \
                 f'--chimScoreDropMax 30 ' + \
                 f'--chimScoreJunctionNonGTAG 0 ' + \
                 f'--chimScoreSeparation 1 ' + \
                 f'--chimSegmentReadGapMax 3 ' + \
                 f'--chimJunctionOverhangMin 10 ' + \
                 f'--outBAMsortingThreadN {threads // 4} ' + \
                 f'--outFilterScoreMin {min_score_filter} ' + \
                 f'--quantMode GeneCounts '
        # f'--alignEndsType EndToEnd ' + \
        if dna:
            # os_str += f'--alignIntronMax 10  --alignEndsType EndToEnd ' 
            # The previous settings --alignIntronMax 10 and --alignEndsType EndToEnd
            # were too restrictive for WGS data, likely filtering out reads spanning
            # structural variations. We remove these specific restrictions.
            # STAR will use the general chimeric detection parameters provided earlier
            # and its default alignment behavior (Local alignment, large default alignIntronMax),
            # which are more suitable for detecting SVs/fusions in WGS.
            pass # Explicitly do nothing here for WGS regarding these two params
        if sep:
            os_str += f'--chimOutType SeparateSAMold ' # --outSAMunmapped Within KeepPairs 
        else:
            os_str += f'--chimMultimapNmax 50 --peOverlapNbasesMin 10 --chimOutType WithinBAM HardClip '

        if gzip:
            os_str += f'--readFilesCommand zcat '
        # 移除输出未匹配序列到Fastx的选项
        if out_unmap_fastx:
            os_str += f'--outReadsUnmapped Fastx '
        if strand:
            os_str += f'--readStrand Reverse'
        os.system(os_str)
        if not out_bam_name == '':
            print('mv',os.path.join(out_dir, "Aligned.sortedByCoord.out.bam"),bam_dir)
            os.system(f'mv {os.path.join(out_dir, "Aligned.sortedByCoord.out.bam")} {bam_dir}')
        os.system(f'samtools index {bam_dir}')
    else:
        log(f"Existing alignment result has been read")

def star_junction_map_inter(in_fq, genome_lib_dir, output_dir, out_bam_name='', min_score_filter=0.66, gzip=True,
                      strand=False, out_unmap_fastx=True, threads=200, sep=False, dna=False):
    """
    CAT cat_star
    调用nvidia STAR aligner, 1G数据耗时大约10分钟,默认参数： --score-gap 1 --num-threads 8 --align-ends-type EndToEnd
    :param threads:
    :param min_score_filter: 归一化后的最小匹配比例(平均reads长度下map数量)
    :param in_fq: --in-fq 输入的测序数据, 字符串以空格隔开
    :param genome_lib_dir: -genome-lib-dir STAR生成的索引，注意--sdb-overhang应为测序数据长度-1，nv4.0.1对应STAR2.7.2a
    :param output_dir: --output-dir 所有中间结果存放的文件夹
    :param out_bam_name: --out-bam 输出的bam文件名
    :param out_unmap_fastx: 是否将unmap 序列单独写入fastx文件
    :param gzip:  输入文件为gz格式
    :return: null
    """
    if not out_bam_name == '':
        bam_dir = os.path.join(os.path.dirname(str(output_dir)), out_bam_name)
    else:
        bam_dir = os.path.join(output_dir, "Aligned.sortedByCoord.out.bam")
    try:
        size = os.path.getsize(bam_dir)
    except Exception:
        size =0
    if not os.path.exists(bam_dir) or size == 0:
        fq_str = ' '.join(in_fq)
        out_dir = str(output_dir) if str(output_dir)[-1] == '/' else str(output_dir) + '/'
        os_str = f'STAR --runThreadN {threads} ' + \
                 f'--genomeDir {str(genome_lib_dir)} ' + \
                 f'--readFilesIn {fq_str} ' + \
                 f'--outFileNamePrefix {out_dir} ' + \
                 f'--genomeLoad NoSharedMemory ' + \
                 f'--limitBAMsortRAM 41244033408 ' + \
                 f'--outSAMtype BAM SortedByCoordinate ' + \
                 f'--outBAMcompression 0 ' + \
                 f'--outFilterMultimapNmax 50  ' + \
                 f'--alignSplicedMateMapLminOverLmate 0.5 ' + \
                 f'--peOverlapNbasesMin 10 ' + \
                 f'--alignSJstitchMismatchNmax 5 -1 5 5 ' + \
                 f'--chimSegmentMin 10 ' + \
                 f'--chimScoreDropMax 30 ' + \
                 f'--chimScoreJunctionNonGTAG 0 ' + \
                 f'--chimScoreSeparation 1 ' + \
                 f'--chimSegmentReadGapMax 3 ' + \
                 f'--chimJunctionOverhangMin 10 ' + \
                 f'--outBAMsortingThreadN {threads // 4} ' + \
                 f'--outFilterScoreMin {min_score_filter} ' + \
                 f'--quantMode GeneCounts '
        # f'--alignEndsType EndToEnd ' + \
        if dna:
            # os_str += f'--alignIntronMax 10  --alignEndsType EndToEnd '
            # Removed restrictive parameters for WGS data analysis when dna=True.
            # STAR's default or other chimeric parameters should handle WGS better.
            pass
        if sep:
            os_str += f'--outSAMunmapped Within KeepPairs --chimOutType SeparateSAMold '
        else:
            os_str += f'--chimMultimapNmax 50 --peOverlapNbasesMin 10 --chimOutType WithinBAM HardClip '

        if gzip:
            os_str += f'--readFilesCommand zcat '
        if out_unmap_fastx:
            os_str += f'--outReadsUnmapped Fastx '
        if strand:
            os_str += f'--readStrand Reverse'
        os.system(os_str)
        if not out_bam_name == '':
            os.system(f'mv {os.path.join(out_dir, "Aligned.sortedByCoord.out.bam")} {bam_dir}')
        os.system(f'samtools index {bam_dir}')
    else:
        log(f"Existing alignment result has been read at {bam_dir}")

def rm_mappability_records(input_sam, output_sam):
    # ***** readme *****
    # This code remove the low mappability records of Chimeric sam by star
    # if the mappability < 1, delete the record locating at this position
    # sys.argv[1]
    # sys.argv[2]
    with open(output_sam, 'w') as OutputFile, tqdm() as pbar:
        ChimericSamFile = codecs.open(input_sam, 'r', encoding='utf-8', errors='ignore')
        lastname = ''
        linestore = []
        lines = ChimericSamFile.readlines()
        for line in lines:
            info = line.split('\t')
            if len(info) < 5:
                continue
            if len(line) > 10:
                if line[0] == '@':
                    continue
                if info[2].find('M') > -1:
                    continue
            if info[0] != lastname:
                poss = []
                for item in linestore:
                    info = item.split('\t')
                    '''
                    if info[5].find('N') > -1:
                        bad = 1
                        break
                    '''
                    poss.append(info[3])
                if len(poss) <= 1 or (len(poss) == 2 and abs(int(poss[0]) - int(poss[1])) <= 10):
                    continue
                for subline in linestore:
                    try:
                        sep = '\t'
                        subinfo = subline.split('\t')
                        # if not subinfo[2].startswith('chr'):
                        # subinfo[2] = 'chr' + subinfo[2]
                        OutputFile.write(sep.join(subinfo))
                    except:
                        error(subline)
                info = line.split('\t')
                lastname = info[0]
                linestore = [line]
            else:
                linestore.append(line)
            if line == '':
                break
            pbar.update()
        ChimericSamFile.close()
        OutputFile.close()


def calculate_cutoff(log_dir, config="high_sensitivity", if_single=False):
    """
    o.1 ffpm = 1cutoff // 10million
    :param log_dir:
    :param config:
    :return:
    """
    avg_reads_len = 100
    # 检查文件是否存在，如果不存在返回默认值
    if not os.path.exists(log_dir):
        error(f"Log file {log_dir} does not exist, using default values: cutoff=2, avg_reads_len=100")
        return 2, 100
        
    with open(log_dir, "r") as f:
        lines = f.readlines()
    # 找到 "Uniquely mapped reads number" 对应的值
    unique_reads = 10000000 * 2
    cut_off = 2
    for line in lines:
        if "Average input read length" in line:
            avg_reads_len = int(line.split("|")[1].strip())
            avg_reads_len = avg_reads_len if if_single else avg_reads_len // 2
        if "Uniquely mapped reads number" in line:
            unique_reads = int(line.split("|")[1].strip())
            break

    if config.lower() == "high_sensitivity":
        cut_off = unique_reads / 10000000
    elif config.lower() == "high_precision":
        cut_off = unique_reads / 847458
    return int(cut_off) if cut_off >= 2 else 2, avg_reads_len


def calculate_entropy(sequence):
    # 统计 AGTC 各字符出现的频率
    char_counts = {'A': 0, 'G': 0, 'T': 0, 'C': 0}
    for char in sequence:
        if char not in char_counts:
            continue
        char_counts[char] += 1

    total_length = len(sequence)

    # 计算熵值
    entropy = 0
    for count in char_counts.values():
        if count > 0:
            probability = count / total_length
            entropy -= probability * math.log2(probability)

    return entropy


def build_gene_index(gtf_file):
    """
    构建基因位置索引
    返回格式: {
        'chr1': [(start1, end1, gene_name1), (start2, end2, gene_name2), ...],
        'chr2': [...],
        ...
    }
    """
    gene_index = {}
    with open(gtf_file) as f:
        for line in f:
            if line.startswith('#'):
                continue
            fields = line.strip().split('\t')
            if fields[2] != 'gene':  # 只处理gene行
                continue
                
            chrom = fields[0]
            start = int(fields[3])
            end = int(fields[4])
            
            # 解析gene_name
            attrs = dict(x.strip().split(' ') for x in fields[8].rstrip(';').split('; '))
            gene_name = attrs.get('gene_name', '').strip('"')
            if not gene_name:
                gene_name = attrs.get('gene_id', '').strip('"')
            
            if not gene_name:
                continue
                
            if chrom not in gene_index:
                gene_index[chrom] = []
            gene_index[chrom].append((start, end, gene_name))
            
    # 对每条染色体的基因按起始位置排序
    for chrom in gene_index:
        gene_index[chrom].sort(key=lambda x: x[0])
        
    return gene_index

def gene_names_at_locus(gene_index, chrom, position):
    """
    查找指定染色体位置对应的基因名
    """
    if chrom not in gene_index:
        return []
    position = int(position)    
    genes = []
    for start, end, gene_name in gene_index[chrom]:
        if start <= position <= end:
            genes.append(gene_name)
        elif start > position:  # 由于已排序,可以提前退出
            break
            
    return genes

def calculate_rpkm_star(input_file, gene_posfile, output_file,total_read=1000000000,dutp=False, ):

    total_reads = total_read
    gene_posfile = open(gene_posfile)
    gene_line = gene_posfile.readlines()
    gene_posfile.close()
    gene_info_dict = dict()
    for idx in range(len(gene_line)):
        line = gene_line[idx]
        info = line.rstrip().split('\t')
        gene_name = info[5] if len(info) == 6 else info[0]
        if 'intergenic' in gene_name:
            continue
        if gene_name not in gene_info_dict:
            # gene_name: name, chr, start, end, type
            gene_info_dict[gene_name] = [info[0], abs(int(info[3]) - int(info[2]))]
            
    # 处理基因表达数据并计算RPKM
    with open(input_file, 'r') as f, open(output_file, 'w') as out:
        for line in f:
            if line.startswith('ENSG'):
                fields = line.strip().split('\t')
                gene_id = fields[0]
                if not dutp:
                    counts = int(fields[1]) if int(fields[1]) != 0 else int(fields[3]) + int(fields[2]) # 使用第二列的数据(同时统计两个链)
                else:
                    counts = int(fields[3])
                if gene_id in gene_info_dict:
                    length = gene_info_dict[gene_id][1]
                    gene_name = gene_info_dict[gene_id][0]
                    
                    # 计算RPKM
                    rpkm = (1000000000 * counts) / (length * total_reads)
                    
                    # 输出格式：gene_name length rpkm
                    out.write(f"{gene_name}\t{counts}\t{rpkm:.2f}\n")
                else:
                    error(f"warning:GID {gene_name} not found in GTF line, please check GTF version")
                    out.write(f"{gene_name}\t{1}\t{0.001}\n")
# 使用示例：
# gene_length_dict = {"ENSG00000223972": 11, "ENSG00000227232": 8146, ...}
# gene_name_dict = {"ENSG00000223972": "DDX11L1", "ENSG00000227232": "WASH7P", ...}
# calculate_rpkm("input.txt", gene_length_dict, gene_name_dict, "output.txt")


def run_in_parallel(func_list, args_list, num_processes):
    # 创建进程池
    pool = multiprocessing.get_context("spawn").Pool(processes=num_processes)
    # 使用进程池并行执行函数
    results = []
    with tqdm(total=len(args_list)) as pbar:
        pbar.set_description("submitting processes")
        for idx, (func, args) in enumerate(zip(func_list, args_list)):
            result = pool.apply_async(func, args=args)
            # result = pool.map_async(func, args)
            results.append(result)
            pbar.update()
    # 关闭进程池 阻塞主进程，等待返回结果
    pool.close()
    pool.join()
    output = []
    with tqdm(total=len(results)) as pbar:
        pbar.set_description("Collecting results processes")
        for result in results:
            output.append(result.get())
            pbar.update()
    return output


def calculate_rpkm(bed_file, bam_file, output_rpkm_txt, total_read=1000000000, dutp=False, calc_total_reads=False, redo=True):
    """
    生成单个样本的全基因组rpkm 文件， 需要输入 bed文件
    :param bed_file:
    :param bam_file:
    :param output_rpkm_txt: gene_name, reads count, rpkm vaule
    :return:
    """
    done_flag = output_rpkm_txt + '.done'
    try:
        size = os.path.getsize(output_rpkm_txt)
    except Exception:
        size =0
    if os.path.exists(done_flag) and os.path.exists(output_rpkm_txt) and not redo and size > 0:
        log('skip rpkm because output file already exists')
        return

    output = subprocess.getoutput(f"samtools idxstats {bam_file}")
    if calc_total_reads:
        total_reads = 0
        for line in output.splitlines():
            fields = line.split('\t')
            if len(fields) >= 3:
                read_count = int(fields[2])
                total_reads += read_count
    else:
        total_reads = total_read
    # print("waiting subprocess running")
    with open(output_rpkm_txt, 'w') as f:
        # f = open('/data1/wwx/sim101/sim1/cat_se/firstmap/fpkm.txt',"r")
        reverse = 's' if dutp else 'S'
        lines = subprocess.getoutput(f"bedtools multicov -bams {bam_file} -bed {bed_file} -{reverse}").splitlines()
        # reverse = 'reverse' if dutp else 'no'
        # lines = subprocess.getoutput(f"htseq-count -f bam -r pos -a 10 -s {reverse} -i gene_id -m union --nonunique none {bam_file} {gtf_file}").splitlines()
        # f.write(f"total_reads\t{total_reads}\t0\n")
        for line in lines:
            fields = line.split('\t')
            length = int(fields[2]) - int(fields[1])
            if length < 1:
                f.write(f"{fields[3]}\t{fields[4]}\t0\n")
            else:
                rpkm = (1000000000 * int(fields[4])) / (length * total_reads)
                f.write(f"{fields[3]}\t{fields[4]}\t{rpkm:.2f}\n")  # \t{length}
    # print('rpkm done')
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')

def anno_samfile(c_samfile, outfile, intergenic, gtffile, gene_index_data='', redo=False):
    """
    生成首列为基因名的sam字段，如果一个位置多个基因名，则使用分号隔开
    :param c_samfile:  sam path
    :param outfile: annotated sam file
    :param gtffile: gtf path
    :return:
    """
    done_flag = outfile + '.done'
    
    try:
        size = os.path.getsize(outfile)
    except Exception:
        size = 0
        
    if os.path.exists(done_flag) and os.path.exists(outfile) and not redo and size != 0:
        log('skip because exist anno sam files')
        return
        
    # 构建基因位置索引
    if gene_index_data == '':
        gene_index = build_gene_index(gtffile)
    else:
        gene_index = gene_index_data
    
    inter_genic = {}  # 用来保存intergenic区域的信息
    with open(outfile, 'w') as outsamfile, open(c_samfile, 'r') as myfile, open(intergenic, 'w') as outinter, tqdm(desc="annotating sam file") as pbar:
        for line in myfile:
            if line[0] == '@':
                continue
            info = line.split('\t')
            chr = info[2]
            pos = int(info[3])
            
            # 使用自定义函数查找基因名
            nameresult = gene_names_at_locus(gene_index, chr, pos)
            if not nameresult:
                nameresult = gene_names_at_locus(gene_index, chr, pos+20)
            if not nameresult:
                nameresult = gene_names_at_locus(gene_index, chr, pos-20)
            if not nameresult:
                nameresult = [f"intergenic-{chr}:{str(pos)}"]
                if chr in inter_genic:
                    inter_genic[chr].append(pos)
                else:
                    inter_genic[chr] = [pos]
                    
            genename = ''
            for item in nameresult:
                genename += item + ';'
            genename = genename[:-1]  # 去除最后的分号
            outsamfile.write(genename + '\t' + line)
            pbar.update()

        for key in inter_genic.keys():
            inter_genic[key].sort()
            for pos in inter_genic[key]:
                outinter.write(f"{key}\t{pos}\n")
                pbar.update()
                
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')
        
    log('annotate sam file done')
    # 这里需要返回一新的list，包含基因注释位置信息，

def solve_clip(str, read_len):
    num = []
    alp = []
    res = []
    start = 0
    scount = 0
    Ndel = 0
    length = len(str)
    lastalp = -1
    for i in range(length):
        if str[i].isalpha():
            alp.append(str[i])
            num.append(int(str[lastalp + 1:i]))
            lastalp = i
    i = 0
    while i < len(alp):
        if alp[i] == 'N':
            for j in range(i):
                if alp[j] == 'S':
                    scount = 1
                    break
            del alp[i]
            Ndel += num[i]
            del num[i]
            continue
        i += 1
    lastm = -1
    i = 0
    while i < len(alp):
        if alp[i] == 'M':
            if lastm == -1:
                lastm = i
                continue
            if lastm == i - 1:
                num[i - 1] += num[i]
                del alp[i]
                del num[i]
                continue
            lastm = i
        i += 1
    numsum = [num[0]]
    for i in range(1, len(num)):
        numsum.append(numsum[-1] + num[i])
    for i in range(len(alp)):
        if alp[i] == 'M':
            if i == 0:
                res = [numsum[0]]
            elif i == len(alp) - 1:
                res.append(numsum[i - 1])
            else:
                res.append(numsum[i - 1])
                res.append(numsum[i])
    for i in range(len(alp)):
        if alp[i] == 'M':
            if i > 0:
                start = numsum[i - 1]
            break
    return [res, alp, start, 0, Ndel, scount]


def fusion_support_junction(in_sam,inter_gene_dir, out_txt, gene_index_data='', redo=False):
    done_flag = out_txt + '.done'
    if os.path.exists(done_flag) and os.path.exists(out_txt) and not redo and os.path.getsize(out_txt) > 0:
        log('skip fusion support because exists')
        return
    else:
        log('finding fusion support')
    inter_geneset = dict()
    with open(inter_gene_dir, 'r') as infile:
        for line in infile:
            info = line.split('\t')
            if info[1] in inter_geneset:
                inter_geneset[info[1]].append((int(info[2]),int(info[3]),info[0]))
            else:
                inter_geneset[info[1]] = [(int(info[2]),int(info[3]),info[0])]

    def find_intergenic(pos, chrs):
        genelist = inter_geneset[chrs]
        for pos1, pos2, gene  in genelist:
            if pos1 <= pos <= pos2:
                return gene
        else:
            error(f"not found {pos} in {chrs} len {len(inter_geneset[chrs])}")

    def reverse_complement(str):
        return str[::-1].replace('A', 't').replace('T', 'a').replace('G', 'c').replace('C', 'g').upper()

    def solve_clip(str, readlen):
        num = []
        alp = []
        res = []
        start = 0
        scount = 0
        Ndel = 0
        length = len(str)
        lastalp = -1
        for i in range(length):
            if str[i].isalpha():
                alp.append(str[i])
                num.append(int(str[lastalp + 1:i]))
                lastalp = i
        i = 0
        while i < len(alp):
            if alp[i] == 'N':
                for j in range(i):
                    if alp[j] == 'S':
                        scount = 1
                        break
                del alp[i]
                Ndel += num[i]
                del num[i]
                continue
            i += 1
        lastm = -1
        i = 0
        while i < len(alp):
            if alp[i] == 'M':
                if lastm == -1:
                    lastm = i
                    continue
                if lastm == i - 1:
                    num[i - 1] += num[i]
                    del alp[i]
                    del num[i]
                    continue
                lastm = i
            i += 1
        numsum = [num[0]]
        for i in range(1, len(num)):
            numsum.append(numsum[-1] + num[i])
        for i in range(len(alp)):
            if alp[i] == 'M':
                if i == 0:
                    res = [numsum[0]]
                elif i == len(alp) - 1:
                    res.append(numsum[i - 1])
                else:
                    res.append(numsum[i - 1])
                    res.append(numsum[i])
        for i in range(len(alp)):
            if alp[i] == 'M':
                if i > 0:
                    start = numsum[i - 1]
                break
        return [res, alp, start, 0, Ndel, scount]

    def TakeoutFusionSupport(lines):
        if len(lines) == 2:  # spanning reads calc from different genes, not only for brkpt
            info1 = lines[0].split('\t')
            info2 = lines[1].split('\t')
            if 'intergenic' in info1[0]:
                info1[0] = find_intergenic(int(info1[4]), info1[3])
            if 'intergenic' in info2[0]:
                info2[0] = find_intergenic(int(info2[4]), info2[3])

            if info1[0] != info2[0]:  # spanning reads calc from different genes, not only for brkpt
                cgene1 = info1[0]
                cgene2 = info2[0]
                chromo1 = info1[3]
                chromo2 = info2[3]
                genelist1 = cgene1.split(';')
                genelist2 = cgene2.split(';')  # separate genes with semicolon
                strand1 = -1 if bool(int(info1[2]) & 16) else 1
                strand2 = -1 if bool(int(info2[2]) & 16) else 1
                brkpnt1 = int(info1[4])
                brkpnt2 = int(info2[4])
                for gene1 in genelist1:
                    for gene2 in genelist2:
                        if gene1 + '\t' + gene2 in geneset:
                            geneset[gene1 + '\t' + gene2][0] += 1
                            geneset[gene1 + '\t' + gene2][4].append(f"{chromo1},{brkpnt1},{chromo2},{brkpnt2},{strand1},{strand2}")
                        elif gene2 + '\t' + gene1 in geneset:
                            geneset[gene2 + '\t' + gene1][0] += 1
                            geneset[gene2 + '\t' + gene1][4].append(f"{chromo2},{brkpnt2},{chromo1},{brkpnt1},{strand2},{strand1}")
                        else:
                            geneset[gene1 + '\t' + gene2] = [1, 0, [], [chromo1, chromo2], [f"{chromo1},{brkpnt1},{chromo2},{brkpnt2},{strand1},{strand2}"]]
        elif len(lines) == 3:  # 三条中有两条序列相同(为chimeric结果)，另外一条是它的mate
            info1 = lines[0].split('\t')
            info2 = lines[1].split('\t')
            info3 = lines[2].split('\t')
            gene1 = info1[0]  # reads_name = info[1]
            gene2 = info2[0]
            gene3 = info3[0]
            if 'intergenic' in gene1:
                info1[0] = find_intergenic(int(info1[4]), info1[3])
            if 'intergenic' in gene2:
                info2[0] = find_intergenic(int(info2[4]), info2[3])
            if 'intergenic' in gene3:
                info3[0] = find_intergenic(int(info3[4]), info3[3])

            if (gene1 != gene2 or gene2 != gene3) and (gene1 == gene2 or gene2 == gene3 or gene1 == gene3) and (gene1 != '' and gene2 != '' and gene3 != ''):
                if info1[10] == info2[10] or info1[10] == reverse_complement(info2[10]):  # select two reads that are the same gene. S is the soft clip(including the clipped part)
                    readinfo1 = info1
                    readinfo2 = info2
                elif info1[10] == info3[10] or info1[10] == reverse_complement(info3[10]):
                    readinfo1 = info1
                    readinfo2 = info3
                elif info2[10] == info3[10] or info2[10] == reverse_complement(info3[10]):
                    readinfo1 = info3
                    readinfo2 = info2
                else:
                    error('Three reads are different!')
                    for ll in lines:
                        print(ll, end='')
                    return thisname
                if readinfo1[0] != readinfo2[0]:  # two reads are from different genes
                    clip1 = readinfo1[6]
                    clip2 = readinfo2[6]
                    readlen = len(readinfo1[10])
                    clipsplit1 = solve_clip(clip1, readlen)
                    clipsplit2 = solve_clip(clip2, readlen)
                    cc = False
                    splitpnt1 = -1
                    splitpnt2 = -1
                    for i in range(len(clipsplit1[0])):
                        for j in range(len(clipsplit2[0])):
                            if clipsplit2[0][j] == clipsplit1[0][i] or clipsplit2[0][j] + clipsplit1[0][i] == readlen:
                                splitpnt1 = clipsplit1[0][i]
                                splitpnt2 = clipsplit2[0][j]
                                cc = True
                                break
                        if cc:
                            break
                    if readlen - 0.5 > splitpnt1 > -0.5 and readlen - 0.5 > splitpnt2 > 0.5:  # split point is in the middle of the read
                        strand1 = "0" if bool(int(readinfo1[2]) & 16) else "1" # 0- 1+
                        strand2 = "0" if bool(int(readinfo2[2]) & 16) else "1" # 0- 1+
                        if clipsplit1[1][i] == 'S':
                            brkpnt1 = int(readinfo1[4])
                            direct1 = "d" + strand1
                        else:
                            brkpnt1 = splitpnt1 - clipsplit1[2] + int(readinfo1[4]) + clipsplit1[4] - 1
                            direct1 = "u" + strand1

                        if clipsplit2[1][j] == 'S':
                            brkpnt2 = int(readinfo2[4])
                            direct2 = "d" + strand2
                        else:
                            brkpnt2 = splitpnt2 - clipsplit2[2] + int(readinfo2[4]) + clipsplit2[4] - 1
                            direct2 = "u" + strand2
                        cgene1 = readinfo1[0]
                        cgene2 = readinfo2[0]
                        chromo1 = readinfo1[3]
                        chromo2 = readinfo2[3]
                        genelist1 = cgene1.split(';')
                        genelist2 = cgene2.split(';')  # separate genes with semicolon
                        for gene1 in genelist1:
                            for gene2 in genelist2:
                                if gene1 + '\t' + gene2 in geneset:
                                    geneset[gene1 + '\t' + gene2][1] += 1
                                    geneset[gene1 + '\t' + gene2][2].append([brkpnt1, brkpnt2, splitpnt1, clipsplit1[2], clipsplit2[2], direct1, direct2])
                                    # geneset[gene1 + '\t' + gene2][4].append(reads_name)
                                elif gene2 + '\t' + gene1 in geneset:
                                    geneset[gene2 + '\t' + gene1][1] += 1
                                    geneset[gene2 + '\t' + gene1][2].append([brkpnt2, brkpnt1, splitpnt2, clipsplit2[2], clipsplit1[2], direct2, direct1])
                                    # geneset[gene2 + '\t' + gene1][4].append(reads_name)
                                else:
                                    geneset[gene1 + '\t' + gene2] = [0, 1, [[brkpnt1, brkpnt2, splitpnt1, clipsplit1[2], clipsplit2[2], direct1, direct2]],
                                                                     [chromo1, chromo2], []]  # [reads_name]
        return ''

    geneset = {}
    infile = open(in_sam)
    outfile = open(out_txt, 'w')
    lastname = ''
    lines = []
    badreadname = ''
    thisname = ''
    with infile:
        for line in infile:
            if len(line) > 0:
                if line[0] == '#':
                    continue
            info = line.split('\t')
            if len(line) > 0:
                thisname = info[1]
            if thisname == badreadname:
                continue
            if thisname == lastname:
                lines.append(line)
            else:
                aa = TakeoutFusionSupport(lines)  # main procedure to record fusion.
                if len(aa) > 1:
                    lastname = aa
                else:
                    lastname = thisname
                lines = [line]
            if len(info[0]) <= 1:  # skip the wrong line
                badreadname = info[1]
                lastname = ''
                lines = []
    TakeoutFusionSupport(lines)  # record rest fusion.
    for key in geneset:
        outfile.write('\t'.join(key.split('\t')[:2]) + '\t' + str(geneset[key][0]) + '\t' + str(geneset[key][1]) + '\t' + geneset[key][3][0] + '\t' + geneset[key][3][1] + '\t')
        posstr = []
        for i in geneset[key][2]:
            # posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + str(i[5]) + ',' + str(i[6]) + ';')
            posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + f"{str(i[5])},{str(i[6])}" + ';')
        posstr = set(posstr)
        for i in posstr:
            outfile.write(i)
        outfile.write('\t')
        namestr = []
        for i in geneset[key][4]:
            # posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + str(i[5]) + ',' + str(i[6]) + ';')
            namestr.append(str(i) + ';')
        namestr = set(namestr)
        for i in namestr:
            outfile.write(i)
        outfile.write('\n')
    infile.close()
    outfile.close()
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')


    if os.path.exists(out_txt) and not redo:
        log('skip fusion support because exists')
        return
    else:
        log('finding fusion support')

    def reverse_complement(str):
        return str[::-1].replace('A', 't').replace('T', 'a').replace('G', 'c').replace('C', 'g').upper()

    def solve_clip(str, readlen):
        num = []
        alp = []
        res = []
        start = 0
        scount = 0
        Ndel = 0
        length = len(str)
        lastalp = -1
        for i in range(length):
            if str[i].isalpha():
                alp.append(str[i])
                num.append(int(str[lastalp + 1:i]))
                lastalp = i
        i = 0
        while i < len(alp):
            if alp[i] == 'N':
                for j in range(i):
                    if alp[j] == 'S':
                        scount = 1
                        break
                del alp[i]
                Ndel += num[i]
                del num[i]
                continue
            i += 1
        lastm = -1
        i = 0
        while i < len(alp):
            if alp[i] == 'M':
                if lastm == -1:
                    lastm = i
                    continue
                if lastm == i - 1:
                    num[i - 1] += num[i]
                    del alp[i]
                    del num[i]
                    continue
                lastm = i
            i += 1
        numsum = [num[0]]
        for i in range(1, len(num)):
            numsum.append(numsum[-1] + num[i])
        for i in range(len(alp)):
            if alp[i] == 'M':
                if i == 0:
                    res = [numsum[0]]
                elif i == len(alp) - 1:
                    res.append(numsum[i - 1])
                else:
                    res.append(numsum[i - 1])
                    res.append(numsum[i])
        for i in range(len(alp)):
            if alp[i] == 'M':
                if i > 0:
                    start = numsum[i - 1]
                break
        return [res, alp, start, 0, Ndel, scount]

    def TakeoutFusionSupport(lines):
        if len(lines) == 2:  # spanning reads calc from different genes, not only for brkpt
            info1 = lines[0].split('\t')
            info2 = lines[1].split('\t')
            if info1[0] != info2[0]:  # spanning reads calc from different genes, not only for brkpt
                cgene1 = info1[0]
                cgene2 = info2[0]
                chromo1 = info1[3]
                chromo2 = info2[3]
                genelist1 = cgene1.split(';')
                genelist2 = cgene2.split(';')  # separate genes with semicolon
                strand1 = -1 if bool(int(info1[2]) & 16) else 1
                strand2 = -1 if bool(int(info2[2]) & 16) else 1
                brkpnt1 = int(info1[4])
                brkpnt2 = int(info2[4])
                for gene1 in genelist1:
                    for gene2 in genelist2:
                        if gene1 + '\t' + gene2 in geneset:
                            geneset[gene1 + '\t' + gene2][0] += 1
                            geneset[gene1 + '\t' + gene2][4].append(f"{chromo1},{brkpnt1},{chromo2},{brkpnt2},{strand1},{strand2}")
                        elif gene2 + '\t' + gene1 in geneset:
                            geneset[gene2 + '\t' + gene1][0] += 1
                            geneset[gene2 + '\t' + gene1][4].append(f"{chromo2},{brkpnt2},{chromo1},{brkpnt1},{strand2},{strand1}")
                        else:
                            geneset[gene1 + '\t' + gene2] = [1, 0, [], [chromo1, chromo2], [f"{chromo1},{brkpnt1},{chromo2},{brkpnt2},{strand1},{strand2}"]]
        elif len(lines) == 3:  # 三条中有两条序列相同(为chimeric结果)，另外一条是它的mate
            info1 = lines[0].split('\t')
            info2 = lines[1].split('\t')
            info3 = lines[2].split('\t')
            reads_name = info[1]
            gene1 = info1[0]  # reads_name = info[1]
            gene2 = info2[0]
            gene3 = info3[0]  # only one gene is different from the other two (which is very near < 100 bp) and filtered out intergenic reads
            if (gene1 != gene2 or gene2 != gene3) and (gene1 == gene2 or gene2 == gene3 or gene1 == gene3) and (gene1 != '' and gene2 != '' and gene3 != ''):
                if info1[10] == info2[10] or info1[10] == reverse_complement(info2[10]):  # select two reads that are the same gene. S is the soft clip(including the clipped part)
                    readinfo1 = info1
                    readinfo2 = info2
                elif info1[10] == info3[10] or info1[10] == reverse_complement(info3[10]):
                    readinfo1 = info1
                    readinfo2 = info3
                elif info2[10] == info3[10] or info2[10] == reverse_complement(info3[10]):
                    readinfo1 = info3
                    readinfo2 = info2
                else:
                    error('Three reads are different!')
                    for ll in lines:
                        print(ll, end='')
                    return thisname
                if readinfo1[0] != readinfo2[0]:  # two reads are from different genes
                    clip1 = readinfo1[6]
                    clip2 = readinfo2[6]
                    readlen = len(readinfo1[10])
                    clipsplit1 = solve_clip(clip1, readlen)
                    clipsplit2 = solve_clip(clip2, readlen)
                    cc = False
                    splitpnt1 = -1
                    splitpnt2 = -1
                    for i in range(len(clipsplit1[0])):
                        for j in range(len(clipsplit2[0])):
                            if clipsplit2[0][j] == clipsplit1[0][i] or clipsplit2[0][j] + clipsplit1[0][i] == readlen:
                                splitpnt1 = clipsplit1[0][i]
                                splitpnt2 = clipsplit2[0][j]
                                cc = True
                                break
                        if cc:
                            break
                    if readlen - 0.5 > splitpnt1 > -0.5 and readlen - 0.5 > splitpnt2 > 0.5:  # split point is in the middle of the read
                        strand1 = "0" if bool(int(readinfo1[2]) & 16) else "1"
                        strand2 = "0" if bool(int(readinfo2[2]) & 16) else "1"
                        if clipsplit1[1][i] == 'S':
                            brkpnt1 = int(readinfo1[4])
                            direct1 = "d" + strand1
                        else:
                            brkpnt1 = splitpnt1 - clipsplit1[2] + int(readinfo1[4]) + clipsplit1[4] - 1
                            direct1 = "u" + strand1

                        if clipsplit2[1][j] == 'S':
                            brkpnt2 = int(readinfo2[4])
                            direct2 = "d" + strand2
                        else:
                            brkpnt2 = splitpnt2 - clipsplit2[2] + int(readinfo2[4]) + clipsplit2[4] - 1
                            direct2 = "u" + strand2
                        cgene1 = readinfo1[0]
                        cgene2 = readinfo2[0]
                        chromo1 = readinfo1[3]
                        chromo2 = readinfo2[3]
                        genelist1 = cgene1.split(';')
                        genelist2 = cgene2.split(';')  # separate genes with semicolon
                        for gene1 in genelist1:
                            for gene2 in genelist2:
                                if gene1 + '\t' + gene2 in geneset:
                                    geneset[gene1 + '\t' + gene2][1] += 1
                                    geneset[gene1 + '\t' + gene2][2].append([brkpnt1, brkpnt2, splitpnt1, clipsplit1[2], clipsplit2[2], direct1, direct2])
                                    # geneset[gene1 + '\t' + gene2][4].append(reads_name)
                                elif gene2 + '\t' + gene1 in geneset:
                                    geneset[gene2 + '\t' + gene1][1] += 1
                                    geneset[gene2 + '\t' + gene1][2].append([brkpnt2, brkpnt1, splitpnt2, clipsplit2[2], clipsplit1[2], direct2, direct1])
                                    # geneset[gene2 + '\t' + gene1][4].append(reads_name)
                                else:
                                    geneset[gene1 + '\t' + gene2] = [0, 1, [[brkpnt1, brkpnt2, splitpnt1, clipsplit1[2], clipsplit2[2], direct1, direct2]],
                                                                     [chromo1, chromo2], []]  # [reads_name]
        return ''

    geneset = {}
    infile = open(in_sam)
    outfile = open(out_txt, 'w')
    lastname = ''
    lines = []
    badreadname = ''
    thisname = ''
    with infile:
        for line in infile:
            if len(line) > 0:
                if line[0] == '#':
                    continue
            info = line.split('\t')
            if len(line) > 0:
                thisname = info[1]
            if thisname == badreadname:
                continue
            if thisname == lastname:
                lines.append(line)
            else:
                aa = TakeoutFusionSupport(lines)  # main procedure to record fusion.
                if len(aa) > 1:
                    lastname = aa
                else:
                    lastname = thisname
                lines = [line]
            if len(info[0]) <= 1:  # skip the wrong line
                badreadname = info[1]
                lastname = ''
                lines = []
    TakeoutFusionSupport(lines)  # record rest fusion.
    for key in geneset:
        outfile.write('\t'.join(key.split('\t')[:2]) + '\t' + str(geneset[key][0]) + '\t' + str(geneset[key][1]) + '\t' + geneset[key][3][0] + '\t' + geneset[key][3][1] + '\t')
        posstr = []
        for i in geneset[key][2]:
            # posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + str(i[5]) + ',' + str(i[6]) + ';')
            posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + f"{str(i[5])},{str(i[6])}" + ';')
        posstr = set(posstr)
        for i in posstr:
            outfile.write(i)
        outfile.write('\t')
        namestr = []
        for i in geneset[key][4]:
            # posstr.append(str(i[0]) + ',' + str(i[1]) + '+' + str(i[2]) + '+' + str(i[3]) + ',' + str(i[4]) + '+' + str(i[5]) + ',' + str(i[6]) + ';')
            namestr.append(str(i) + ';')
        namestr = set(namestr)
        for i in namestr:
            outfile.write(i)
        outfile.write('\n')
    infile.close()
    outfile.close()


def binary_search_inter(arr, target):
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = left + (right - left) // 2

        if int(arr[mid][0]) == target:
            return mid
        elif int(arr[mid][0]) < target:
            left = mid + 1
        else:
            right = mid - 1

    return left
def get_gene_pos_bed(gtf_path, inter_genic, out_pos_txt,inter_pos_dir, out_exon_bed, redo=True):
    """
    # python {programdir}/bin/GetExonPos.py {args.GenomeDir}/ref_annot.gtf.added > {args.GenomeDir}/exon_probe.hg19.gene.new.bed
    # python {programdir}/bin/GetGenePos.py {args.GenomeDir}/ref_annot.gtf.added > {args.GenomeDir}/GenePos.txt
    :param redo:
    :param out_exon_bed:
    :param out_pos_txt:
    :param gtf_path:
    :return:
    """
    intergenic_region = {}
    start_dict = {}
    end_dict = {}
    done_flag = out_pos_txt + '.done'
    if os.path.exists(done_flag) and os.path.exists(inter_pos_dir) and not redo:
        return
    with open(gtf_path, "r") as reffile, open(inter_genic, 'r') as intergenic:
        intergenic_list = intergenic.readlines()
        gtf_list = reffile.readlines()
        totals = len(gtf_list) + len(intergenic_list)
    with open(out_pos_txt, 'w') as outfile, open(out_exon_bed, 'w') as bed_file, open(inter_pos_dir, 'w') as inter_file, tqdm(desc='get gene bed files', total=totals) as pbar: # open(out_exon_bed, 'w') as bed_file,
        blocked_genenameset = []
        for line in gtf_list:
            if line.startswith('#'):
                continue
            info = line.split('\t')
            if info[2] == 'gene':
                chromo = info[0]
                start = info[3]
                end = info[4]
                geneinfo = info[8].split('; ')
                genename = ''
                geneid = ''
                for item in geneinfo:
                    if item.find('gene_name') > -1:
                        genename = item[11:-1]
                    if item.find('gene_type') > -1:
                        genetype = item[11:-1]
                    if item.find('gene_biotype') > -1:
                        genetype = item[14:-1]
                    if item.find('gene_id') > -1:
                        geneid = item[9:-1]
                if genename == '':
                    genename = geneid
                if genename == '':
                    continue
                if genename not in blocked_genenameset:
                    outfile.writelines(genename + '\t' + chromo + '\t' + start + '\t' + end + '\t' + genetype + '\t' + geneid + '\n')
                    # bed_file.writelines(chromo + '\t' + start + '\t' + end + '\t' + genename + '\t' + geneid + '\n')
                if chromo not in start_dict:
                    start_dict[chromo] = [(int(start),genename)]
                    end_dict[chromo] = [(int(end),genename)]
                else:
                    start_dict[chromo].append((int(start),genename))
                    end_dict[chromo].append((int(end),genename))
            pbar.update()

        for key in start_dict.keys():
            start_dict[key].sort(key=lambda x: x[0])
            end_dict[key].sort(key=lambda x: x[0])

        window = 2000
        # 构建一个dict，key为染色体，value为start，
        for line in intergenic_list:
            chrom, pos = tuple(line.split('\t'))
            try:
                up_idx = binary_search_inter(start_dict[chrom], int(pos))
                down_idx = binary_search_inter(end_dict[chrom], int(pos))
                up_pos, up_gene = tuple(start_dict[chrom][up_idx - 1]) if up_idx > 0 else (0 if int(pos) - window < 0 else int(pos) - window, f'chr{chrom}')
                down_pos, down_gene = tuple(end_dict[chrom][down_idx]) if down_idx < len(end_dict[chrom]) else (int(pos) + window, f'chr{chrom}')
            except KeyError:
                up_pos, up_gene, down_pos, down_gene = 0 if int(pos) - window < 0 else int(pos) - window, f'chr{chrom}', int(pos)+ window, f'chr{chrom}'

            # 将每一个intergenic结果加入到每一个区间中
            intergenic_region.setdefault((chrom, int(up_pos), int(down_pos), up_gene, down_gene), []).append(int(pos))
            pbar.update()

        for key, value in intergenic_region.items():
            chrom, up_pos, down_pos, up_gene, down_gene = key
            intergenic_region[key] = sorted(intergenic_region[key])
            start, end = up_pos, down_pos
            if abs(down_pos - up_pos) >= 1500:  # 2000为窗口大小
                value.sort()
                # if len(value)>1:
                #     region = abs(value[-1] - value[0])
            genename = f"intergenic-{up_gene}-{down_gene}"
            outfile.writelines(genename + '\t' + chrom + '\t' + str(start) + '\t' + str(end) + '\t' + 'intergenic' + '\n')
            inter_file.writelines(genename + '\t' + chrom + '\t' + str(start) + '\t' + str(end) + '\t' + 'intergenic' + '\n')
            bed_file.writelines(chrom + '\t' + str(start) + '\t' + str(end) + '\t' + genename + '\n')
            pbar.update()
        # 创建完成标记文件            
        with open(done_flag, 'w') as f:
            f.write('done')



def scoring_fusions(fusion_support_dir, inter_gene_dir, rpkm_dir, anno_sam_dir, out_score_dir, redo=True):
    """
    生成每个样品中每个结果的得分矩阵 # gene1 gene2 score= sqrt(log2(1+rpkm_gene1)+log2(1+rpkm_gene2)) chromo1 chromo2 site1 site2 #_of_isoform sample
    :param fusion_support_dir:
    :param rpkm_dir: # gene rc_num
    :param anno_sam_dir: # gene samline
    :param out_score_dir:
    :return:
    """
    done_flag = out_score_dir + '.done'
    if os.path.exists(done_flag) and os.path.exists(out_score_dir) and not redo:
        log('skip because scoring fusion already exists')
        return
    else:
        log('scoring fusions ')

    inter_geneset = dict()
    with open(inter_gene_dir, 'r') as infile:
        for line in infile:
            info = line.split('\t')
            if info[1] in inter_geneset:
                inter_geneset[info[1]].append((int(info[2]),int(info[3]),info[0]))
            else:
                inter_geneset[info[1]] = [(int(info[2]),int(info[3]),info[0])]

    def find_intergenic(pos, chrs):
        genelist = inter_geneset[chrs]
        for pos1, pos2, gene  in genelist:
            if pos1 < pos < pos2:
                return gene
        else:
            error(f"warning: not found {pos} in {chrs} len {len(inter_geneset[chrs])}")
    def add_count(genenum, q=1.0):
        genenum = genenum.split('.')[0]
        if genenum in expr_dic:
            expr_dic[genenum] += q
        else:
            expr_dic[genenum] = q

    fusion_matrix = {}
    fusion_pos = {}
    expr_dic = {}
    good_dist = 20
    emcmpscore_dic = {}
    fsfile = open(fusion_support_dir)
    exprfile = open(rpkm_dir)
    samfile = open(anno_sam_dir)
    lastgene = ''
    totalrc = 0
    for line in exprfile.readlines():
        info = line.split('\t')
        gene = info[0]
        rc = int(info[1])
        if gene == lastgene:  #
            totalrc += rc
            continue
        if lastgene != '':
            expr_dic[lastgene] = totalrc
        lastgene = gene
        totalrc = rc
    exprfile.close()
    expr_dic[lastgene] = totalrc
    lastname = ''
    lines = []
    badreadname = ''
    for line in samfile.readlines():  # 给每个嵌合基因赋值0.5表达量
        if line[0] == '#':
            continue
        info = line.split('\t')
        thisname = info[1]
        if thisname == badreadname:
            continue
        if thisname == lastname:
            lines.append(line)
        else:
            if len(lines) == 2:
                info1 = lines[0].split('\t')
                info2 = lines[1].split('\t')
                if 'intergenic' in info1[0]:
                    info1[0] = find_intergenic(int(info1[4]), info1[3]) + ';'
                if 'intergenic' in info2[0]:
                    info2[0] = find_intergenic(int(info2[4]), info2[3]) + ';'
                if info1[0] != info2[0]:
                    gene1 = info1[0]
                    gene2 = info2[0]
                    # chromo1 = info1[3]
                    # chromo2 = info2[3]
                    add_count(gene1)
                    add_count(gene2)
            elif len(lines) == 3:
                info1 = lines[0].split('\t')
                info2 = lines[1].split('\t')
                info3 = lines[2].split('\t')
                gene1 = info1[0].split('.')[0]
                gene2 = info2[0].split('.')[0]
                gene3 = info3[0].split('.')[0]
                if 'intergenic' in gene1:
                    info1[0] = find_intergenic(int(info1[4]), info1[3]) + ';'
                if 'intergenic' in gene2:
                    info2[0] = find_intergenic(int(info2[4]), info2[3]) + ';'
                if 'intergenic' in gene3:
                    info3[0] = find_intergenic(int(info3[4]), info3[3]) + ';'
                if gene1 != gene2 or gene2 != gene3:
                    if info1[10] == info2[10] or info1[10] == reverse_complement(info2[10]):
                        add_count(gene1, 0.5)
                        add_count(gene2, 0.5)
                        add_count(gene3)
                    elif info1[10] == info3[10] or info1[10] == reverse_complement(info3[10]):
                        add_count(gene1, 0.5)
                        add_count(gene2)
                        add_count(gene3, 0.5)
                    elif info2[10] == info3[10] or info2[10] == reverse_complement(info3[10]):
                        add_count(gene1)
                        add_count(gene2, 0.5)
                        add_count(gene3, 0.5)
                    else:
                        sys.stderr.write('err:' + info1[1])
                        # lines = [line]
                        # lastname = thisname
                        # readinfo2 = [1]
                        # readinfo1 = [1]  # don't run codes below, just want to read lines
            lines = [line]
            lastname = thisname
    samfile.close()
    for line in fsfile.readlines():  # fusion_support
        info = line.split('\t')
        gene1 = info[0]
        gene2 = info[1]
        if gene1 == '' or gene2 == '':
            continue
        chromo1 = info[4]
        chromo2 = info[5]
        encompass = int(info[2])
        totalcount = int(info[3])
        if totalcount + encompass == 0:
            continue
        splitreadinfo = info[6].split(';')
        splitreadinfo = list(set(splitreadinfo))  # remove duplication
        encmpscore = encompass
        subscore = []
        Pos = {}
        try:
            scale1 = expr_dic[gene1]
            scale2 = expr_dic[gene2]
        except:
            # sys.stderr.write('unexpect gene pair' + gene1 + '\t' + gene2 + '\t')
            continue
        scale = math.sqrt(math.log(1 + scale1, 2) * math.log(1 + scale2, 2))
        subgrp = []
        for item in splitreadinfo:  # 计算软剪切
            if len(item) > 3:
                item_info = item.split('+')
                pos = item_info[0].split(',')
                if pos[0] + ',' + pos[1] in Pos:
                    Pos[pos[0] + ',' + pos[1]] += 1
                else:
                    Pos[pos[0] + ',' + pos[1]] = 1
                soft_clip = item_info[2].split(',')
                edit_score = max(50 - abs(50 - int(item_info[1])) - int(soft_clip[0]) - int(soft_clip[1]), 0)  # 编辑得分=50-|50-位置| - 软剪切1 - 软剪切2
                if edit_score > 12:
                    avg_score = 12 + (edit_score - 12) / 10
                else:
                    avg_score = edit_score
                if len(subgrp) == 0:
                    subgrp = [{pos[0] + ',' + pos[1]: 1}]
                    subscore.append(avg_score)
                else:
                    fin = False
                    for j in range(len(subgrp)):
                        for key in subgrp[j]:
                            grpos0 = key.split(',')[0]
                            grpos1 = key.split(',')[1]
                            if abs(int(pos[0]) - int(grpos0)) <= 20 and abs(int(pos[1]) - int(grpos1)) <= 20:
                                fin = True
                                if pos[0] + ',' + pos[1] in subgrp[j]:
                                    subgrp[j][pos[0] + ',' + pos[1]] += 1
                                else:
                                    subgrp[j][pos[0] + ',' + pos[1]] = 1
                                subscore[j] += avg_score
                                break
                        if fin:
                            break
                    if not fin:
                        subgrp.append({pos[0] + ',' + pos[1]: 1})
                        subscore.append(avg_score)
        rawscore = []
        for j in subscore:
            if j > 0.5 or encmpscore > 0:
                # rawscore.append(sigmoid((j + encmpscore) / 20 - 1.7))
                rawscore.append(pow(1 + (j + encmpscore) / (7 + scale), 1.3))
            else:
                rawscore.append(0)
        rev = False
        ave_pos = []
        for mdict in subgrp:  # calculate average pos for each cluster
            left = 0
            right = 0
            cc = 0
            for key in mdict:
                pos = key.split(',')
                left += int(pos[0]) * mdict[key]
                right += int(pos[1]) * mdict[key]
                cc += mdict[key]
            left = left / cc
            right = right / cc
            ave_pos.append([left, right, cc])
        if gene1 + '\t' + gene2 in fusion_matrix:  # combine fusion
            if len(subgrp) == 0:
                if gene1 + '\t' + gene2 in emcmpscore_dic:
                    emcmpscore_dic[gene1 + '\t' + gene2] += rawscore
                elif gene2 + '\t' + gene1 in emcmpscore_dic:
                    emcmpscore_dic[gene2 + '\t' + gene1] += rawscore
                else:
                    emcmpscore_dic[gene1 + '\t' + gene2] = rawscore
            for j in range(len(subgrp)):
                if len(fusion_pos[gene1 + '\t' + gene2][1]) == 0 and len(subgrp) > 0:
                    fusion_matrix[gene1 + '\t' + gene2] = rawscore
                    for k in range(len(subgrp)):
                        fusion_pos[gene1 + '\t' + gene2][1].append([subgrp[k], ave_pos[k], [0], 1])
                else:
                    for subpos in ave_pos:
                        dist = []
                        for k in fusion_pos[gene1 + '\t' + gene2][1]:
                            d1 = abs(k[1][0] - subpos[0])
                            d2 = abs(k[1][1] - subpos[1])
                            if d1 <= good_dist and d2 <= good_dist:
                                dist.append(d1 + d2)
                            else:
                                dist.append(10 * good_dist)
                        if len(dist) > 0:
                            if min(dist) >= 3 * good_dist:
                                fusion_pos[gene1 + '\t' + gene2][1].append([subgrp[j], ave_pos[j], [0], 1])
                                fusion_matrix[gene1 + '\t' + gene2].append(rawscore[j])
                            else:
                                smallindex = dist.index(min(dist))
                                fusion_matrix[gene1 + '\t' + gene2][smallindex] += rawscore[j]
                                old = fusion_pos[gene1 + '\t' + gene2][1][smallindex][1]
                                newcc = subpos[2] + old[2]
                                newleft = (old[2] * old[0] + subpos[2] * subpos[0]) / newcc
                                newright = (old[2] * old[1] + subpos[2] * subpos[1]) / newcc
                                fusion_pos[gene1 + '\t' + gene2][1][smallindex][1] = [newleft, newright, newcc]
                                fusion_pos[gene1 + '\t' + gene2][1][smallindex][2].append(0)
                                fusion_pos[gene1 + '\t' + gene2][1][smallindex][3] += 1
            gene = gene1 + '\t' + gene2
        elif gene2 + '\t' + gene1 in fusion_matrix:
            if len(subgrp) == 0:
                if gene1 + '\t' + gene2 in emcmpscore_dic:
                    emcmpscore_dic[gene1 + '\t' + gene2] += rawscore
                elif gene2 + '\t' + gene1 in emcmpscore_dic:
                    emcmpscore_dic[gene2 + '\t' + gene1] += rawscore
                else:
                    emcmpscore_dic[gene1 + '\t' + gene2] = rawscore
            for j in range(len(subgrp)):
                if len(fusion_pos[gene2 + '\t' + gene1][1]) == 0 and len(subgrp) > 0:
                    fusion_matrix[gene2 + '\t' + gene1] = rawscore
                    for k in range(len(subgrp)):
                        fusion_pos[gene2 + '\t' + gene1][1].append(
                            [subgrp[j], [ave_pos[j][1], ave_pos[j][0], ave_pos[j][2]], [0], 1])
                else:
                    for subpos in ave_pos:
                        dist = []
                        for k in fusion_pos[gene2 + '\t' + gene1][1]:
                            d1 = abs(k[1][0] - subpos[1])
                            d2 = abs(k[1][1] - subpos[0])
                            if d1 <= good_dist and d2 <= good_dist:
                                dist.append(d1 + d2)
                            else:
                                dist.append(10 * good_dist)
                        if min(dist) >= 3 * good_dist:
                            fusion_pos[gene2 + '\t' + gene1][1].append(
                                [subgrp[j], [ave_pos[j][1], ave_pos[j][0], ave_pos[j][2]], [0], 1])
                            fusion_matrix[gene2 + '\t' + gene1].append(rawscore[j])
                        else:
                            smallindex = dist.index(min(dist))
                            fusion_matrix[gene2 + '\t' + gene1][smallindex] += rawscore[j]
                            old = fusion_pos[gene2 + '\t' + gene1][1][smallindex][1]
                            newcc = subpos[2] + old[2]
                            newleft = (old[2] * old[0] + subpos[2] * subpos[1]) / newcc
                            newright = (old[2] * old[1] + subpos[2] * subpos[0]) / newcc
                            fusion_pos[gene2 + '\t' + gene1][1][smallindex][1] = [newleft, newright, newcc]
                            fusion_pos[gene2 + '\t' + gene1][1][smallindex][2].append(0)
                            fusion_pos[gene2 + '\t' + gene1][1][smallindex][3] += 1
            gene = gene2 + '\t' + gene1
            rev = True
        else:
            if len(subgrp) == 0:
                if gene1 + '\t' + gene2 in emcmpscore_dic:
                    emcmpscore_dic[gene1 + '\t' + gene2] += rawscore
                elif gene2 + '\t' + gene1 in emcmpscore_dic:
                    emcmpscore_dic[gene2 + '\t' + gene1] += rawscore
                else:
                    emcmpscore_dic[gene1 + '\t' + gene2] = rawscore
            fusion_matrix[gene1 + '\t' + gene2] = rawscore  # 生成基因之间的得分矩阵
            fusion_pos[gene1 + '\t' + gene2] = [[chromo1, chromo2], []]  # 融合位置为多组位置
            for k in range(len(subgrp)):
                fusion_pos[gene1 + '\t' + gene2][1].append([subgrp[k], ave_pos[k], [0], 1])
            gene = gene1 + '\t' + gene2
    fsfile.close()
    exprfile.close()
    '''
    for key in emcmpscore_dic:
        if key in fusion_matrix:
            for i in range(len(fusion_matrix[key])):
                fusion_matrix[key][i] += emcmpscore_dic[key]
    '''
    for gene in fusion_matrix:  # 合并处理每一个样品的矩阵
        temp = fusion_pos[gene][1]
        for i in range(len(temp)):
            keylist = sorted(temp[i][0], key=temp[i][0].__getitem__, reverse=True)
            possum = 0
            countlist = []
            for key in keylist:
                possum += temp[i][0][key]
                countlist.append(int(temp[i][0][key]))
            if possum > 0 and max(countlist) / possum >= 0.4:
                for key in temp[i][0]:
                    if key == keylist[0]:
                        pos0 = int(keylist[0].split(',')[0])
                        pos1 = int(keylist[0].split(',')[1])
                        if abs(pos0 - temp[i][1][0]) + abs(pos1 - temp[i][1][1]) < abs(pos1 - temp[i][1][0]) + abs(
                                pos0 - temp[i][1][1]):
                            fusion_pos[gene][1][i].append([pos0, pos1])
                        else:
                            fusion_pos[gene][1][i].append([pos1, pos0])
                        break
            else:
                fusion_pos[gene][1][i].append([-1, -1])
    templines = []
    for gene in fusion_matrix:
        for i in range(len(fusion_pos[gene][1])):
            if fusion_pos[gene][1][i][4][0] > -0.5:
                genepart = gene.split('\t')
                templine = genepart[0] + '\t' + genepart[1] + '\t' + str(
                    fusion_matrix[gene][i]) + '\t' + fusion_pos[gene][0][0] + '\t' + fusion_pos[gene][0][1] + '\t' \
                           + str(fusion_pos[gene][1][i][4][0]) + '\t' + str(fusion_pos[gene][1][i][4][1]) + '\t' + str(i) \
                           + '\t' + str(fusion_pos[gene][1][i][3])
                templine += '\n'
                templines.append(templine)
    linedic = {}
    for line in templines:
        info = line.split('\t')
        score = float(info[2])
        linedic[line] = score
    with open(out_score_dir, "w") as outfile:
        for key in sorted(linedic, key=linedic.__getitem__, reverse=True):
            # print(key, end='')
            outfile.write(key)
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')


def gc_content(str1, str2):
    l1 = len(str1)
    l2 = len(str2)
    count = 0
    for i in range(l1):
        if str1[i].upper() == 'G' or str1[i].upper() == 'C':
            count += 1
    res1 = count / l1
    count = 0
    for i in range(l2):
        if str2[i].upper() == 'G' or str2[i].upper() == 'C':
            count += 1
    res2 = count / l2
    return [res1, res2]


def findbrkpnt_sw_result(string, tailpos, halfwidth):
    aa = []
    for i in range(len(string)):
        if string[i] != '-':
            aa.append(string[i])
    if tailpos < halfwidth:
        return len(string) + halfwidth - tailpos
    if tailpos - len(aa) >= halfwidth:
        return - tailpos + len(aa) + halfwidth
    j = len(string) - 1
    start = tailpos
    while tailpos > halfwidth:
        if string[j] != '-':
            start -= 1
        j -= 1
        if start == halfwidth:
            break
    return j + 1


def getline(thefilepath, desired_line_number):
    if desired_line_number < 1:
        return ''
    for current_line_number, line in enumerate(open(thefilepath, 'rU')):
        if current_line_number == desired_line_number - 1:
            return line
    return ''


def get_pattern(fusion_score, ref_fa_dir, out_res_txt, redo=False):
    """
    fusion score = gene1 gene2 score= sqrt(log2(1+rpkm_gene1)+log2(1+rpkm_gene2)) chromo1 chromo2 site1 site2 #_of_isoform sample
    string1 = res1u.lower() + res1d.upper()   200bp exon
    string2 = res2u.lower() + res2d.upper()   200bp exon
    fusion score + '\t-\t-\t0\t' + str(gccontent[0]) + '\t' + str(gccontent[1]) + '\t0\t0\t' + string1 + '\t' + string2 + '\n'
    :param fusion_score:
    :param ref_fa_dir:
    :param out_res_txt: Homo.txt
    :return:
    """
    done_flag = out_res_txt + '.done'
    try:
        size = os.path.getsize(out_res_txt)
    except Exception:
        size =0
    if os.path.exists(done_flag) and os.path.exists(out_res_txt) and not redo and size > 0:
        log('skip because the fusion pattern already exists')
        return
    else:
        log('getting pattern of chimeric')


    def get_tcga_string(chrs, start, end):
        start = 0 if start < 0 else start
        sequence = reference.fetch(chrs, start, end)
        return sequence

    window_width = 10
    halfwindowslength = 100
    fusionfile = open(fusion_score)  # fusion_score
    # reference = open(ref_fa_dir)  # ref_fa_dir
    reference = pysam.FastaFile(ref_fa_dir)
    currentchr = ''
    refdict = {}

    with open(out_res_txt, 'w') as f:  #

        allline = fusionfile.readlines()
        for line in allline:
            if line[0] == '#':
                continue
            info = line.split('\t')
            gene1 = info[0]
            gene2 = info[1]
            chr1 = info[3]  # .replace(' ', '')
            chr2 = info[4]  # .replace(' ', '')
            pos1 = int(info[5].replace(' ', ''))
            pos2 = int(info[6].replace(' ', ''))
            exoninterval1 = -1
            exoninterval2 = -1
            res1d = get_tcga_string(chr1, pos1, pos1 + halfwindowslength)
            res1u = get_tcga_string(chr1, pos1 - halfwindowslength, pos1 - 1)
            res2d = get_tcga_string(chr2, pos2, pos2 + halfwindowslength)
            res2u = get_tcga_string(chr2, pos2 - halfwindowslength, pos2 - 1)
     
            string1 = res1u.lower() + res1d.upper()
            string2 = res2u.lower() + res2d.upper()
            if len(string1) <= 100 or len(string2) <= 100:
                continue
            gccontent = gc_content(string1, string2)

            f.write(line.rstrip() + '\t-\t-\t0\t' + str(gccontent[0]) + '\t' + str(gccontent[1]) + '\t0\t0\t' + string1 + '\t' + string2 + '\n')

    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')


def solve_known_fusion(in_fusion_known):
    """
    :param in_fusion_known:
    :return: chr1 + '\t' + chr2: [(pos1, pos2, st1, st2)]
    """
    known_list = {}
    if in_fusion_known.endswith('.gz'):
        fk_file = gzip.open(in_fusion_known, 'rt')
    else:
        fk_file = open(in_fusion_known, 'r')
    fk = fk_file.readlines()
    fk_file.close()
    for line in fk:
        if line.startswith('#'):
            gene1, gene2 = tuple(line[1:].strip().split('\t'))
            continue
        else:
            info = line.strip().split('\t')
            if len(info) > 2 and ':' in info[1]:
                chr1 = info[0].split(':')[0][1:]
                chr2 = info[1].split(':')[0][1:]
                st1 = info[0].split(':')[0][:1]
                st2 = info[1].split(':')[0][:1]
                pos1 = tuple(info[0].split(':')[1].split('-'))
                pos2 = tuple(info[1].split(':')[1].split('-'))
                key = chr1 + '\t' + chr2
                rev_key = chr2 + '\t' + chr1
                if key not in known_list and rev_key not in known_list:
                    known_list[key] = [(pos1, pos2, st1, st2, gene1, gene2)]
                elif key in known_list:
                    known_list[key].append((pos1, pos2, st1, st2, gene1, gene2))
                elif rev_key in known_list:
                    known_list[rev_key].append((pos2, pos1, st2, st1, gene2, gene1))
    return known_list


def find_distribution(fs_dir, inter_gene_dir, rpkm_dir, anno_sam_dir, homo_feat, reads_dir, out_inter, train_seq_len=100, redo=False):
    """

    :param train_seq_len:
    :param known_dir:
    :param redo:
    :param fs_dir: support
    :param rpkm_dir: rpkm
    :param anno_sam_dir:
    :param homo_feat:  score + gc + exonseq
    :param reads_dir: fusion_read ： readseq(60) brkpt pos1 pos2
    :param out_inter: mid_dist
    :return:
    """
    done_flag = out_inter + '.done'
    try:
        size = os.path.getsize(reads_dir)
    except Exception:
        size = 0
    if os.path.exists(done_flag) and os.path.exists(out_inter) and not redo and size > 0:
        log('skip because distribution file exist')
        return
    else:
        log('getting distribution files')

    inter_geneset = defaultdict(list)
    with open(inter_gene_dir) as f:
        for line in f:
            info = line.strip().split('\t')
            inter_geneset[info[1]].append((int(info[2]), int(info[3]), info[0]))

    def find_intergenic(pos, chrs):
        for pos1, pos2, gene in inter_geneset[chrs]:
            if pos1 < pos < pos2:
                return gene
        else:
            error(f"warning: not found {pos} in {chrs} len {len(inter_geneset[chrs])}")

    def add_count(genename, q=1.0):
        genename = genename.split(';')
        for gene in genename:
            gene = gene.split('.')[0]
            if gene in expr_dic:
                if expr_dic[gene][1] == i:
                    expr_dic[gene][0][-1] += q
                else:
                    for k1 in range(expr_dic[gene][1] + 1, i):
                        expr_dic[gene][0].append(0)
                    expr_dic[gene][0].append(q)
                    expr_dic[gene][1] = i
            else:
                expr_dic[gene] = [[], i]
                for k1 in range(start, i):
                    expr_dic[gene][0].append(0)
                expr_dic[gene][0].append(q)

    def add_count2(genename, q=1.0):
        genename = genename.split('.')[0]
        if genename in ChimericExprDic:
            ChimericExprDic[genename] += q
        else:
            ChimericExprDic[genename] = q

    # homology_dic[chr1 + '\t' + chr2 + '\t' + pos1 + '\t' + pos2] = [homoscore, gccontent, count, read1, read2]
    # fusion score + '\t-\t-\t0\t' + str(gccontent[0]) + '\t' + str(gccontent[1]) + '\t0\t0\t' + string1 + '\t' + string2 + '\n'
    argnum = len(sys.argv)
    start = 0
    last = 0

    fusion_matrix = {}
    encompassing_matrix = {}
    fusion_pos = {}
    expr_dic = {}
    ChimericExprDic = {}
    homology_dic = {}
    fusionscore_dic = {}
    good_dist = 1
    homology_result_file = open(homo_feat)
    # for finding reads near the brkpnts
    candidate_vector, non_canonical = {}, {}
    for line in homology_result_file.readlines():
        if line[0] == '#':
            continue
        info = line.split('\t')
        try:
            fusionscore = float(info[2])
            chr1 = info[3]
            pos1 = info[5]
            chr2 = info[4].replace(' ', '')
            pos2 = info[6]
            homoscore = info[11]
            gccontent = [info[12], info[13]]
            count = info[8]
            read1 = info[16]
            read2 = info[17].replace('\n', '').replace('\r', '')
            homology_dic[chr1 + '\t' + chr2 + '\t' + pos1 + '\t' + pos2] = [homoscore, gccontent, count, read1, read2]
            fusionscore_dic[str(info[0]) + '\t' + str(info[1])] = fusionscore
        except IndexError:
            # print(info)
            pass
    homology_result_file.close()
    i = 1
    in_support_file = open(fs_dir)
    exprfile = open(rpkm_dir)
    samfile = open(anno_sam_dir)
    lastgene = ''
    totalrc = 0
    for line in exprfile.readlines():  # 统计表达量
        info = line.split('\t')
        gene = info[0]
        rc = int(info[1])
        if gene == lastgene:
            totalrc += rc
            continue
        if lastgene != '':
            add_count(lastgene, totalrc)
        lastgene = gene
        totalrc = rc
    add_count(lastgene, totalrc)
    lastname = ''
    lines = []
    badreadname = ''
    allsamfilelines = samfile.readlines()
    readlength = 1000
    # 添加chimeric reads作为表达量的一部分
    for line in allsamfilelines:  # 这里可以优化到前面
        if line[0] == '#':
            continue
        info = line.split('\t')
        thisname = info[1]
        if thisname == badreadname:
            continue
        if thisname == lastname:
            lines.append(line)
        else:
            if len(lines) == 2:  # 两个reads 1+1
                info1 = lines[0].split('\t')
                info2 = lines[1].split('\t')
                if 'intergenic' in info1[0]:
                    info1[0] = find_intergenic(int(info1[4]), info1[3]) + ';'
                if 'intergenic' in info2[0]:
                    info2[0] = find_intergenic(int(info2[4]), info2[3]) + ';'
                if info1[0] != info2[0]:
                    gene1 = info1[0]
                    gene2 = info2[0]
                    add_count(gene1)
                    add_count(gene2)
                    add_count2(gene1)
                    add_count2(gene2)
            elif len(lines) == 3:  # 三个reads 0.5+0.5+1
                info1 = lines[0].split('\t')
                info2 = lines[1].split('\t')
                info3 = lines[2].split('\t')
                gene1 = info1[0].split('.')[0]
                gene2 = info2[0].split('.')[0]
                gene3 = info3[0].split('.')[0]
                if 'intergenic' in gene1:
                    info1[0] = find_intergenic(int(info1[4]), info1[3]) + ';'
                if 'intergenic' in gene2:
                    info2[0] = find_intergenic(int(info2[4]), info2[3]) + ';'
                if 'intergenic' in gene3:
                    info3[0] = find_intergenic(int(info3[4]), info3[3]) + ';'
                if gene1 != gene2 or gene2 != gene3:
                    readlength = len(info1[10])
                    if info1[10] == info2[10] or info1[10] == reverse_complement(info2[10]):
                        add_count(gene1, 0.5)
                        add_count(gene2, 0.5)
                        add_count(gene3)
                        add_count2(gene1, 0.5)
                        add_count2(gene2, 0.5)
                        add_count2(gene3)
                    elif info1[10] == info3[10] or info1[10] == reverse_complement(info3[10]):
                        add_count(gene1, 0.5)
                        add_count(gene2)
                        add_count(gene3, 0.5)
                        add_count2(gene1, 0.5)
                        add_count2(gene2)
                        add_count2(gene3, 0.5)
                    elif info2[10] == info3[10] or info2[10] == reverse_complement(info3[10]):
                        add_count(gene1)
                        add_count(gene2, 0.5)
                        add_count(gene3, 0.5)
                        add_count2(gene1)
                        add_count2(gene2, 0.5)
                        add_count2(gene3, 0.5)
            lines = [line]
            lastname = thisname
    candidate_list = []  # 29244
    for line in in_support_file.readlines():  # 慢 这里读取 fusion support 计算平均断点，分离了isoform ，然后更新了fusion_matrix 和 encompassing_matrix
        info = line.split('\t')
        gene1 = info[0]
        gene2 = info[1]
        chromo1 = info[4]
        chromo2 = info[5]
        splitcount = int(info[3])
        if splitcount == 0:  # 这里删除了没有split read的fusion,
            continue
        splitreadinfo = info[6].split(';')  # split read position
        splitreadinfo = list(set(splitreadinfo))  # remove duplication
        subscore = []
        Pos = {}
        subgrp = []
        for item in splitreadinfo:
            if len(item) > 3:
                iteminfo = item.split('+')
                if not 6 <= int(iteminfo[1]) <= readlength - 6:  # 6-994
                    continue
                pos = iteminfo[0].split(',')
                if pos[0] + ',' + pos[1] in Pos:
                    Pos[pos[0] + ',' + pos[1]] += 1
                else:
                    Pos[pos[0] + ',' + pos[1]] = 1
                s_score = 1
                if len(subgrp) == 0:
                    subgrp = [{pos[0] + ',' + pos[1]: 1}]
                    subscore.append(s_score)  # 1
                else:
                    fin = False
                    for j in range(len(subgrp)):  # each cluster
                        for key in subgrp[j]:  # each pos in cluster
                            grpos0 = key.split(',')[0]
                            grpos1 = key.split(',')[1]
                            if abs(int(pos[0]) - int(grpos0)) <= 3 * good_dist and abs(int(pos[1]) - int(grpos1)) <= 3 * good_dist:
                                fin = True
                                if pos[0] + ',' + pos[1] in subgrp[j]:
                                    subgrp[j][pos[0] + ',' + pos[1]] += 1
                                else:
                                    subgrp[j][pos[0] + ',' + pos[1]] = 1
                                subscore[j] += s_score  # 1
                                break
                        if fin:
                            break
                    if not fin:
                        subgrp.append({pos[0] + ',' + pos[1]: 1})
                        subscore.append(s_score)
        if len(subgrp) == 0:
            continue
        rawscore = []
        for j in subscore:
            if j > 0.5:
                rawscore.append(j)
            else:
                rawscore.append(0)
        ave_pos = []
        for mdict in subgrp:  # calculate average pos for each cluster
            left = 0
            right = 0
            s_count = 0
            for key in mdict:
                pos = key.split(',')
                left += int(pos[0]) * mdict[key]
                right += int(pos[1]) * mdict[key]
                s_count += mdict[key]
            left = int(left / s_count)
            right = int(right / s_count)
            ave_pos.append([left, right, s_count])  # calculate average pos for each cluster
        if gene1 + '\t' + gene2 in fusion_matrix:  # merge the same gene pair 28959
            added = list(np.zeros(len(fusion_matrix[gene1 + '\t' + gene2])))  # 0 0 0 0
            for j in range(len(subgrp)):  # each cluster
                dist = []
                for k in fusion_pos[gene1 + '\t' + gene2][1]:
                    d1 = abs(k[1][0] - ave_pos[j][0])  # distance between two clusters
                    d2 = abs(k[1][1] - ave_pos[j][1])
                    if d1 <= good_dist and d2 <= good_dist:  # if the distance is less than 3*good_dist
                        dist.append(d1 + d2)
                    else:
                        dist.append(10 * good_dist)
                if min(dist) >= 3 * good_dist:
                    fusion_pos[gene1 + '\t' + gene2][1].append([subgrp[j], ave_pos[j], [1]])
                    fusion_matrix[gene1 + '\t' + gene2].append([rawscore[j]])
                    added.append(0)
                else:
                    smallindex = dist.index(min(dist))
                    if added[smallindex] == 0:
                        fusion_matrix[gene1 + '\t' + gene2][smallindex].append(rawscore[j])
                        added[smallindex] = 1
                    else:
                        fusion_matrix[gene1 + '\t' + gene2][smallindex][-1] += (rawscore[j])
                    old = fusion_pos[gene1 + '\t' + gene2][1][smallindex][1]
                    newsc = ave_pos[j][2] + old[2]
                    newleft = int((old[2] * old[0] + ave_pos[j][2] * ave_pos[j][0]) / newsc)
                    newright = int((old[2] * old[1] + ave_pos[j][2] * ave_pos[j][1]) / newsc)
                    fusion_pos[gene1 + '\t' + gene2][1][smallindex][1] = [newleft, newright, newsc]
                    fusion_pos[gene1 + '\t' + gene2][1][smallindex][2].append(1)
                if not [gene1, gene2, chromo1, chromo2, ave_pos[j][0], ave_pos[j][1]] in candidate_list and not [gene2, gene1, chromo2, chromo1, ave_pos[j][1], ave_pos[j][0]] in candidate_list:
                    candidate_list.append([gene1, gene2, chromo1, chromo2, ave_pos[j][0], ave_pos[j][1]])
        elif gene2 + '\t' + gene1 in fusion_matrix:
            added = list(np.zeros(len(fusion_matrix[gene2 + '\t' + gene1])))
            for j in range(len(subgrp)):
                dist = []
                for k in fusion_pos[gene2 + '\t' + gene1][1]:
                    d1 = abs(k[1][0] - ave_pos[j][1])
                    d2 = abs(k[1][1] - ave_pos[j][0])
                    if d1 <= good_dist and d2 <= good_dist:
                        dist.append(d1 + d2)
                    else:
                        dist.append(10 * good_dist)
                if min(dist) >= 3 * good_dist:
                    fusion_pos[gene2 + '\t' + gene1][1].append([subgrp[j], [ave_pos[j][1], ave_pos[j][0], ave_pos[j][2]], [1]])
                    fusion_matrix[gene2 + '\t' + gene1].append([rawscore[j]])
                    added.append(0)
                else:
                    smallindex = dist.index(min(dist))
                    if added[smallindex] == 0:
                        fusion_matrix[gene2 + '\t' + gene1][smallindex].append(rawscore[j])
                        added[smallindex] = 1
                    else:
                        fusion_matrix[gene2 + '\t' + gene1][smallindex][-1] += (rawscore[j])
                    old = fusion_pos[gene2 + '\t' + gene1][1][smallindex][1]
                    newsc = ave_pos[j][2] + old[2]
                    newleft = int((old[2] * old[0] + ave_pos[j][2] * ave_pos[j][1]) / newsc)
                    newright = int((old[2] * old[1] + ave_pos[j][2] * ave_pos[j][0]) / newsc)
                    fusion_pos[gene2 + '\t' + gene1][1][smallindex][1] = [newleft, newright, newsc]
                    fusion_pos[gene2 + '\t' + gene1][1][smallindex][2].append(1)
                if not [gene1, gene2, chromo1, chromo2, ave_pos[j][0], ave_pos[j][1]] in candidate_list and not [gene2, gene1, chromo2, chromo1, ave_pos[j][1], ave_pos[j][0]] in candidate_list:
                    candidate_list.append([gene1, gene2, chromo1, chromo2, ave_pos[j][0], ave_pos[j][1]])
        else:
            fusion_matrix[gene1 + '\t' + gene2] = []  # new gene pair
            for item in rawscore:
                fusion_matrix[gene1 + '\t' + gene2].append([item])  # this point cvt to list
            fusion_pos[gene1 + '\t' + gene2] = [[chromo1, chromo2], []]
            for k in range(len(subgrp)):
                fusion_pos[gene1 + '\t' + gene2][1].append([subgrp[k], ave_pos[k], [1]])
                if not [gene1, gene2, chromo1, chromo2, ave_pos[k][0], ave_pos[k][1]] in candidate_list and not [gene2, gene1, chromo2, chromo1, ave_pos[k][1], ave_pos[k][0]] in candidate_list:
                    candidate_list.append([gene1, gene2, chromo1, chromo2, ave_pos[k][0], ave_pos[k][1]])
        encompass = int(info[2])  # spanning reads between gene1 and gene2
        if gene1 + '\t' + gene2 in encompassing_matrix:
            if encompass > 0:
                encompassing_matrix[gene1 + '\t' + gene2].append((encompass, info[7]))
        elif gene2 + '\t' + gene1 in encompassing_matrix:
            if encompass > 0:
                encompassing_matrix[gene2 + '\t' + gene1].append((encompass, info[7]))
        else:
            if encompass > 0:
                encompassing_matrix[gene1 + '\t' + gene2] = [(encompass, info[7])]
            else:
                encompassing_matrix[gene1 + '\t' + gene2] = []
    for l in range(len(candidate_list)): # pos1 == 31619433 or pos2 == 31924786
        thischr1 = candidate_list[l][2]
        thischr2 = candidate_list[l][3]
        pos1 = int(candidate_list[l][4])
        pos2 = int(candidate_list[l][5])
        if thischr1 > thischr2 or (thischr1 == thischr2 and pos2 > pos1):
            thischr1, thischr2 = thischr2, thischr1
            pos1, pos2 = pos2, pos1
        if not (thischr1, thischr2, pos1, pos2) in candidate_vector:  # 21727 pos  [{('12', '15', 64794, 76196444): []}, {('2', '2', 175585205, 175536784): []}] 18514
            candidate_vector[(thischr1, thischr2, pos1, pos2)] = []
            
    # extracting reads
    for line in allsamfilelines:
        if line[0] == '#':
            continue
        info = line.split('\t')
        thisname = info[1]
        if thisname == badreadname:
            continue
        if thisname == lastname:
            lines.append(line)
        else:
            if len(lines) == 2:
                pass
            elif len(lines) == 3:
                info1 = lines[0].split('\t')
                info2 = lines[1].split('\t')
                info3 = lines[2].split('\t')
                gene1 = info1[0].split('.')[0]
                gene2 = info2[0].split('.')[0]
                gene3 = info3[0].split('.')[0]
                if gene1 != gene2 or gene2 != gene3:
                    if info1[10] == info2[10] or info1[10] == reverse_complement(info2[10]):
                        readinfo1 = info1
                        readinfo2 = info2
                    elif info1[10] == info3[10] or info1[10] == reverse_complement(info3[10]):
                        readinfo1 = info1
                        readinfo2 = info3
                    elif info2[10] == info3[10] or info2[10] == reverse_complement(info3[10]):
                        readinfo1 = info3
                        readinfo2 = info2
                    else:
                        readinfo2 = [1]
                        readinfo1 = [1]  # don't run codes below, just want to read lines
                    if len(readinfo1) > 1 and len(gene1) > 1 and len(gene2) > 1 and len(gene3) > 1:  # rm intergenic
                        chromo1 = readinfo1[3]
                        chromo2 = readinfo2[3]
                        clip1 = readinfo1[6]
                        clip2 = readinfo2[6]
                        readlen = len(readinfo1[10])
                        clipsplit1 = solve_clip(clip1, readlen)
                        clipsplit2 = solve_clip(clip2, readlen)
                        s_count = False
                        splitpnt1 = -1
                        splitpnt2 = -1
                        for i in range(len(clipsplit1[0])):
                            for j in range(len(clipsplit2[0])):
                                if clipsplit2[0][j] == clipsplit1[0][i] or clipsplit2[0][j] + clipsplit1[0][i] == readlen:
                                    splitpnt1 = clipsplit1[0][i]
                                    splitpnt2 = clipsplit2[0][j]
                                    s_count = True
                                    break
                            if s_count:
                                break  # 找到一个断点
                        if True:  # 这里判断是否要去除anchor过短的结果，现在每个junction对应多个reads结果
                            # if readlen * 0.2 < splitpnt1 < readlen * 0.8 and readlen * 0.2 < splitpnt2 < readlen * 0.8: # 去除了anchor过短的结果
                            strand1 = "-" if bool(int(readinfo1[2]) & 16) else "+"
                            strand2 = "-" if bool(int(readinfo2[2]) & 16) else "+"
                            if clipsplit1[1][i] == 'S':  # 判断方向
                                brkpnt1 = int(readinfo1[4])  # d : down ->   u ： up <-  strand:mapping strand
                                direct1 = '+'  # 'd' + strand1  # +down -up
                            else:
                                brkpnt1 = splitpnt1 - clipsplit1[2] + int(readinfo1[4]) + clipsplit1[4] - 1
                                direct1 = '-'  # 'u' + strand1

                            if clipsplit2[1][j] == 'S':
                                brkpnt2 = int(readinfo2[4])  # strand = "-" if bool(int(readinfo2[2]) & 16)
                                direct2 = '+'  # 'd' + strand2  # +d -u
                            else:
                                brkpnt2 = splitpnt2 - clipsplit2[2] + int(readinfo2[4]) + clipsplit2[4] - 1
                                direct2 = '-'  # 'u' + strand2

                        thisposlist = [chromo1, chromo2, brkpnt1, brkpnt2]  # 来自reads的断点位置
                        exchange = False
                        if thisposlist[0] > thisposlist[1] or (thisposlist[0] == thisposlist[1] and thisposlist[3] > thisposlist[2]): # 保证chr1 < chr2
                            thisposlist = [thisposlist[1], thisposlist[0], thisposlist[3], thisposlist[2]] # strand1, strand2 = strand2, strand1
                            exchange = True

                        found = False
                        # 这里是查找平均断点位置处是否有reads，如果找到了，就生成参考序列，否则生成带有偏移的参考序列
                        posindex = (thisposlist[0], thisposlist[1], thisposlist[2], thisposlist[3])
                        thisposindex = posindex
                        for k1 in range(-3, 4):
                            if found == True:
                                break
                            for k2 in range(-3, 4):
                                if (thisposlist[0], thisposlist[1], thisposlist[2] + k1, thisposlist[3] + k2) in candidate_vector:
                                    found = True
                                    thisposindex = (thisposlist[0], thisposlist[1], thisposlist[2] + k1, thisposlist[3] + k2)
                                    break
                        # 这里开始提取序列
                        extractedRead, mid_idx = '', train_seq_len // 2
                        if readlen < train_seq_len:
                            mid_idx = readlen // 2

                        if thisposindex in candidate_vector and candidate_vector[thisposindex]:  # 如果已有
                            # 只有当新序列更长，或者断点位置更接近中间时才更新
                            current_seq_len = len(candidate_vector[thisposindex][0])
                            current_bp_pos = candidate_vector[thisposindex][1]
                            # 计算当前断点偏离中间的程度
                            current_deviation = abs(current_bp_pos - current_seq_len/2)
                            
                            # 计算新断点偏离中间的程度
                            if current_deviation != 0:  # 如果断点需要更新
                                # 优化提取逻辑，确保序列长度为train_seq_len，且断点尽量居中
                                if readlen >= train_seq_len:
                                    # 理想情况：断点在中间位置
                                    ideal_start = max(0, splitpnt1 - mid_idx)
                                    # 计算结束位置，确保不超过原始read长度，且提取长度不超过train_seq_len
                                    ideal_end = min(readlen, ideal_start + train_seq_len) 
                                    extractedRead = readinfo1[10][ideal_start:ideal_end]
                                    inbrkpnt = splitpnt1 - ideal_start
                                else:
                                    # 如果序列本身不够长，直接使用原始序列
                                    extractedRead = readinfo1[10]
                                    inbrkpnt = splitpnt1
                                    # Assign default values for debug print when readlen < train_seq_len
                                    ideal_start = 0
                                    ideal_end = readlen
                                    
                                # 计算新的偏离程度
                                new_deviation = abs(inbrkpnt - len(extractedRead)/2)
                                # 比较长度和偏离程度，更新条件: 1)新序列更长 或 2)相同长度但断点更居中
                                if len(extractedRead) >= current_seq_len*0.9 and new_deviation < current_deviation:
                                    if direct1 == '+': # 如果是
                                        # Conditional Debug Print
                                        # if thisposindex[:2] == ('19', '19') and abs(thisposindex[2] - 580782) < 10 and abs(thisposindex[3] - 13135835) < 10:
                                        #     print(f"[DEBUG Update Existing] Before direct1 reverse: inbrkpnt={inbrkpnt}, len={len(extractedRead)}")
                                        extractedRead = reverse_complement(extractedRead)
                                        inbrkpnt = len(extractedRead) - 1 - inbrkpnt # Corrected calculation
                                        # Conditional Debug Print
                                        # if thisposindex[:2] == ('19', '19') and abs(thisposindex[2] - 580782) < 10 and abs(thisposindex[3] - 13135835) < 10:
                                        #     print(f"[DEBUG Update Existing] After direct1 reverse: inbrkpnt={inbrkpnt}, len={len(extractedRead)}")
                                    if exchange:
                                        # Conditional Debug Print
                                        # if thisposindex[:2] == ('19', '19') and abs(thisposindex[2] - 580782) < 10 and abs(thisposindex[3] - 13135835) < 10:
                                        #     print(f"[DEBUG Update Existing] Before exchange reverse: inbrkpnt={inbrkpnt}, len={len(extractedRead)}")
                                        extractedRead = reverse_complement(extractedRead)
                                        inbrkpnt = len(extractedRead) - 1 - inbrkpnt # Corrected calculation
                                        # Conditional Debug Print
                                        # if thisposindex[:2] == ('19', '19') and abs(thisposindex[2] - 580782) < 10 and abs(thisposindex[3] - 13135835) < 10:
                                        #     print(f"[DEBUG Update Existing] After exchange reverse: inbrkpnt={inbrkpnt}, len={len(extractedRead)}")
                                        direct1, direct2, strand1, strand2 = direct2, direct1, strand2, strand1
                                    
                                    # 确保断点位置为正值且在序列范围内
                                    final_inbrkpnt_before_clip = inbrkpnt
                                    inbrkpnt = max(0, min(inbrkpnt, len(extractedRead)))
                                    # Conditional Debug Print
                                    # if thisposindex[:2] == ('19', '19') and abs(thisposindex[2] - 580782) < 10 and abs(thisposindex[3] - 13135835) < 10:
                                    #     print(f"[DEBUG Update Existing] Final clipped inbrkpnt: {inbrkpnt} (was {final_inbrkpnt_before_clip})")

                                    candidate_vector[thisposindex][0] = extractedRead
                                    candidate_vector[thisposindex][1] = inbrkpnt
                        else:
                            # 全新的提取逻辑，优先考虑断点居中
                            if readlen >= train_seq_len:
                                # 尝试将断点放在序列中间
                                ideal_start = max(0, splitpnt1 - mid_idx)
                                # 计算结束位置，确保不超过原始read长度，且提取长度不超过train_seq_len
                                ideal_end = min(readlen, ideal_start + train_seq_len) 
                                extractedRead = readinfo1[10][ideal_start:ideal_end]
                                inbrkpnt = splitpnt1 - ideal_start
                            else:
                                # 对于短于目标长度的序列，直接使用原始序列
                                extractedRead = readinfo1[10]
                                inbrkpnt = splitpnt1
                                # Assign default values for debug print when readlen < train_seq_len
                                ideal_start = 0
                                ideal_end = readlen
                            if direct1 == '+':
                                extractedRead = reverse_complement(extractedRead)
                                inbrkpnt = len(extractedRead) - 1 - inbrkpnt # Corrected calculation
                            if exchange:
                                extractedRead = reverse_complement(extractedRead)
                                inbrkpnt = len(extractedRead) - 1 - inbrkpnt # Corrected calculation
                                direct1, direct2, strand1, strand2 = direct2, direct1, strand2, strand1
                            
                            # 确保断点位置为正值且在序列范围内
                            final_inbrkpnt_before_clip = inbrkpnt
                            inbrkpnt = max(0, min(inbrkpnt, len(extractedRead)))
                            
                            # 确保所有变量都已正确定义
                            if extractedRead and isinstance(inbrkpnt, int) and direct1 is not None and direct2 is not None and strand1 is not None and strand2 is not None:
                                candidate_vector[thisposindex] = [extractedRead, inbrkpnt, direct1, direct2, strand1, strand2]
                            else:
                                error('error in extract sequence')
            lines = [line]
            lastname = thisname
    samfile.close()
    in_support_file.close()
    exprfile.close()

    for gene in fusion_matrix:  # fusion_matrix 28959, ====  fusion_pos 28959
        temp = fusion_pos[gene][1]
        for i in range(len(temp)):
            keylist = sorted(temp[i][0], key=temp[i][0].__getitem__, reverse=True)
            possum = 0
            countlist = []
            for key in keylist:
                possum += temp[i][0][key]
                countlist.append(int(temp[i][0][key]))
            if possum > 0 and max(countlist) / possum >= 0.4:  # 如果表达量小于一个簇内的0.4, 则不考虑，possum为簇内的总表达量
                for key in temp[i][0]:
                    if key == keylist[0]:
                        pos0 = int(keylist[0].split(',')[0])
                        pos1 = int(keylist[0].split(',')[1])
                        if abs(pos0 - int(temp[i][1][0])) + abs(pos1 - int(temp[i][1][1])) < abs(pos1 - int(temp[i][1][0])) + abs(pos0 - int(temp[i][1][1])):  # 保证pos0 < pos1
                            fusion_pos[gene][1][i].append([pos0, pos1])
                        else:
                            fusion_pos[gene][1][i].append([pos1, pos0])
                        break
            else:
                fusion_pos[gene][1][i].append([-1, -1])
                
    templines = []
    for gene in fusion_matrix:
        for i in range(len(fusion_pos[gene][1])):
            if fusion_pos[gene][1][i][3][0] > -0.5:
                genepart = gene.split('\t')
                usecol = fusion_pos[gene][1][i][2]
                try:
                    expr_a = []
                    thisgenename = genepart[0].split('.')[0]
                    for col in usecol:
                        expr_a.append(expr_dic[thisgenename][0][col - start])
                except:
                    array_size = max(1, last - start + 1) if last >= start else 1
                    expr_a = list(np.zeros(array_size, int))
                    continue
                try:
                    expr_b = []
                    thisgenename = genepart[1].split('.')[0]
                    for col in usecol:
                        expr_b.append(expr_dic[thisgenename][0][col - start])
                except:
                    array_size = max(1, last - start + 1) if last >= start else 1
                    expr_b = list(np.zeros(array_size, int))
                    continue
                if fusion_pos[gene][0][0] + '\t' + fusion_pos[gene][0][1] + '\t' + str(fusion_pos[gene][1][i][3][0]) + '\t' \
                        + str(fusion_pos[gene][1][i][3][1]) in homology_dic:
                    [homoscore, gccontent, count, read1, read2] = homology_dic[fusion_pos[gene][0][0] + '\t' + fusion_pos[gene][0][1]
                                                                               + '\t' + str(fusion_pos[gene][1][i][3][0]) + '\t' + str(
                        fusion_pos[gene][1][i][3][1])]
                elif fusion_pos[gene][0][1] + '\t' + fusion_pos[gene][0][0] + '\t' + str(fusion_pos[gene][1][i][3][1]) + '\t' \
                        + str(fusion_pos[gene][1][i][3][0]) in homology_dic:
                    [homoscore, gccontent, count, read1, read2] = homology_dic[fusion_pos[gene][0][1] + '\t' + fusion_pos[gene][0][0]
                                                                               + '\t' + str(fusion_pos[gene][1][i][3][1]) + '\t' + str(
                        fusion_pos[gene][1][i][3][0])]
                else:
                    continue
                engene = gene
                if gene not in encompassing_matrix:
                    engene = genepart[1] + '\t' + genepart[0]
                if len(encompassing_matrix[engene]) == 1:
                    e_info = f"{encompassing_matrix[engene][0][0]}+{encompassing_matrix[engene][0][1]}"
                else:
                    e_info = str(encompassing_matrix[engene])

                templine = genepart[0] + '\t' + genepart[1] + '\t' + \
                           str(len(fusion_matrix[gene][i])) + '\t' + str(fusion_matrix[gene][i]) + '\t' + \
                           str(len(encompassing_matrix[engene])) + '\t' + e_info + '\t' + \
                           fusion_pos[gene][0][0] + '\t' + fusion_pos[gene][0][1] + '\t' + str(fusion_pos[gene][1][i][3][0]) + \
                           '\t' + str(fusion_pos[gene][1][i][3][1]) + '\t' + str(i) + '\t' + homoscore + '\t' + \
                           gccontent[0] + '\t' + gccontent[1] + '\t' + str(expr_a) + '\t' + str(expr_b) + '\t' + read1 + '\t' + read2
                templines.append(templine)
    uselines = []
    for i in range(len(templines)):  # templines 29073
        '''
                spanning_info = [item.split(',') for item in EncompassingMatrix[thisgene1 + '\t' + thisgene2][0][1].split(';')]
                for item in spanning_info: # 判断chr1和chr2是否相同
                    item[1], item[3] # pos1, pos2
                    item[4], item[5] # strand1, strand2
                    if (item[0], item[2]) == (thischr1, thischr2):
                        pass
                    elif (item[2], item[0]) == (fusion_pos[gene][0][0], fusion_pos[gene][0][1]):
                        pass
        '''
        info = templines[i].split('\t')
        thisgene1 = info[0]  # thisgene ==encompass gene
        thisgene2 = info[1]
        thischr1 = info[6]
        thischr2 = info[7]
        thispos1 = int(info[8])
        thispos2 = int(info[9])
        exchange = False
        if thischr1 > thischr2 or (thischr1 == thischr2 and thispos2 > thispos1):
            thisgene1, thisgene2 = thisgene2, thisgene1
            thischr1, thischr2 = thischr2, thischr1
            thispos1, thispos2 = thispos2, thispos1
            exchange = True
        thisposlist = [thischr1, thischr2, thispos1, thispos2]  # 来自reads的断点位置
        found = False
        for k1 in range(-3, 4):
            for k2 in range(-3, 4):
                if (thisposlist[0], thisposlist[1], thisposlist[2] + k1, thisposlist[3] + k2) in candidate_vector:  # ('13', '22', 97484743, 29440877)  ('13', '22', 97484749, 29440883)
                    found = True
                    thisposindex = (thisposlist[0], thisposlist[1], thisposlist[2] + k1, thisposlist[3] + k2)
        if found:
            if candidate_vector[thisposindex]:  # 少了
                if len(info[5].split('+')) != 2:  # 额外的格式验证，不符合的直接跳过
                    encompass, pos_str = 0, ''  # print('error in dump encompass vector')
                else:
                    encompass, pos_str = tuple(info[5].split('+'))
                encompass = int(encompass)
                spanning_info = [item.split(',') for item in pos_str.split(';')]
                # this_driet1, this_driet2 = candidate_vector[thisposindex][2], candidate_vector[thisposindex][3]
                # this_strand1, this_strand2 = candidate_vector[thisposindex][4], candidate_vector[thisposindex][5]
                # (thischr1, thischr2, this_pos1, this_pos2) = thisposindex
                # Retrieve stored information
                stored_read_seq = candidate_vector[thisposindex][0]
                stored_brkpt = candidate_vector[thisposindex][1]
                stored_direct1, stored_direct2 = candidate_vector[thisposindex][2], candidate_vector[thisposindex][3]
                stored_strand1, stored_strand2 = candidate_vector[thisposindex][4], candidate_vector[thisposindex][5]

                # Filter encompass reads based on directionality
                valid_encompass = 0
                for item in spanning_info:  # 判断chr1和chr2是否相同
                    if len(item) != 6:
                        continue
                    spos1, spos2 = int(item[1]), int(item[3])  # spanning pos1, pos2
                    s_chr1, s_chr2 = item[0], item[2]
                    # Align spanning info order with stored standardized order (pos1 <= pos2)
                    current_spos1, current_spos2 = spos1, spos2
                    current_s_chr1, current_s_chr2 = s_chr1, s_chr2
                    if exchange: # If original order was swapped for standardization
                        current_spos1, current_spos2 = spos2, spos1
                        current_s_chr1, current_s_chr2 = s_chr2, s_chr1
                    
                    # Check chromosome consistency
                    if (current_s_chr1 != thisposindex[0]) or (current_s_chr2 != thisposindex[1]):
                        continue # Chromosomes don't match standardized order

                    # 判断read在参考基因组上的位置 确定融合方向, spanning应该在相同链的延伸方向上
                    valid = True
                    if stored_direct1 == '+' and current_spos1 < thisposindex[2]: # stored_direct1 corresponds to standardized pos1
                        valid = False
                    elif stored_direct1 == '-' and current_spos1 > thisposindex[2]:
                        valid = False
                    if stored_direct2 == '+' and current_spos2 < thisposindex[3]: # stored_direct2 corresponds to standardized pos2
                        valid = False
                    elif stored_direct2 == '-' and current_spos2 > thisposindex[3]:
                        valid = False
                    
                    if valid:
                        valid_encompass += 1
                
                # Use filtered encompass count
                encompass = valid_encompass
                info[5] = str(encompass)  # 重新赋值
                line_res = '\t'.join(info)
                if exchange:
                    final_direct1, final_direct2 = stored_direct2, stored_direct1
                    final_strand1, final_strand2 = stored_strand2, stored_strand1
                else:
                    final_direct1, final_direct2 = stored_direct1, stored_direct2
                    final_strand1, final_strand2 = stored_strand1, stored_strand2
                
                # Always use the stored sequence and breakpoint
                output_read_seq = stored_read_seq
                output_brkpt = stored_brkpt

                uselines.append(f"{line_res.rstrip()}\t{output_read_seq}\t{output_brkpt}\t{final_direct1}\t{final_direct2}\t{final_strand1}\t{final_strand2}")
    linedic = {}
    readfile = open(reads_dir, 'w')  # fusion read
    interfile = open(out_inter, 'w')  # mid
    for line in uselines:  # uselines 1049
        info = line.split('\t')
        score = len(info[3])
        linedic[line] = score
    sorted_items = sorted(linedic.items(), key=lambda item: item[0])
    for key, score in sorted_items:
        info = key.split('\t')
        read = info[18]
        splitpos = info[19]
        chromo1 = info[6]
        chromo2 = info[7]
        if chromo1 in {"MT", "mt", 'chrm'} or chromo2 in {"MT", "mt", 'chrm'}:
            continue
        pos1 = info[8]
        pos2 = info[9]
        readfile.write(read + '\t' + splitpos + '\t' + chromo1 + ':' + pos1 + ':' + info[20] + '\t' + chromo2 + ':' +
                       pos2 + ':' + info[21] + '\t' + info[0] + '\t' + info[1] + '\t' + info[3] + '\n')
        interfile.write(key + '\n')  # ChiDist_middle.txt
    readfile.close()
    interfile.close()
    total_reads = f"total_candidate: {len(uselines)}"
    log(total_reads)
    with open(done_flag, 'w') as f:
        f.write('done')


def knwon_fusion(fusion_file, knwon_fusion):
    f_file = pd.read_csv(fusion_file, sep='\t', header=None)
    out_knwon_dir = os.path.join(os.path.dirname(fusion_file), 'known.txt')
    knonw_list = []
    known_dict = solve_known_fusion(knwon_fusion)
    for idx, info in f_file.iterrows():
        chromo1 = info[6]
        chromo2 = info[7]
        pos1 = int(info[8])
        pos2 = int(info[9])
        key = chromo1 + '\t' + chromo2
        rev_key = chromo2 + '\t' + chromo1
        # known_dict {chromo1 + '/t' + chromo2:[(pos1, pos2, st1, st2, gene1, gene2)]}
        if key in known_dict:
            for item in known_dict[key]:
                if int(item[0][0]) <= pos1 <= int(item[0][1]) and int(item[1][0]) <= pos2 <= int(item[1][1]):
                    knonw_list.append(info)
        elif rev_key in known_dict:
            for item in known_dict[rev_key]:
                if int(item[0][0]) <= pos2 <= int(item[0][1]) and int(item[1][0]) <= pos1 <= int(item[1][1]):
                    knonw_list.append(info)
    pd.DataFrame(knonw_list).to_csv(out_knwon_dir, sep='\t', index=False, header=False)


def pass_gene_res(chi_dist, out_res_dir, redo=False):
    done_flag = out_res_dir + '.done'
    if os.path.exists(done_flag) and os.path.exists(out_res_dir) and not redo:
        log('skip because file exists')
        return
    # out_path = os.path.dirname(out_res_dir)
    err_fomat =0
    # 合并两个文件
    line2 = '0' + "\t" + '0' + "\t" + '0' + "\n"
    with open(chi_dist, "r") as dist, open(out_res_dir, "w") as pred:
        for line1 in dist:
            line = line1.strip() + "\t" + line2
            if line.count('\t') in {26}:
                pred.write(line)
            else:
                err_fomat += 1
    if err_fomat>0:
        error(f'format error: {err_fomat}')
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')


def map_filter(sam_in='/data1/wwx/sim101/SRR534293/cat_se_dump/firstmap/Chimeric.out.sam', sam_out='/data1/wwx/sim101/SRR534293/cat_se_dump/firstmap/Chimeric.filter.out.sam'):
    ChimericSamFile = codecs.open(sam_in, 'r', encoding='utf-8', errors='ignore')
    OutputFile = open(sam_out, 'w')
    lastname = ''
    linestore = []
    lines = ChimericSamFile.readlines()
    with tqdm(total=len(lines)) as pbar:
        for line in lines:
            info = line.split('\t')
            pbar.update(1)
            if len(info) < 5:
                continue
            if len(line) > 10:
                if line[0] == '@':
                    continue
                if info[2].find('M') > -1:
                    continue
            if info[0] != lastname:
                poss = []
                for item in linestore:
                    info = item.split('\t')
                    poss.append(info[3])
                if len(poss) <= 1 or (len(poss) == 2 and abs(int(poss[0]) - int(poss[1])) <= 10):
                    continue
                for subline in linestore:
                    try:
                        sep = '\t'
                        subinfo = subline.split('\t')
                        OutputFile.write(sep.join(subinfo))
                    except:
                        error(subline)
                info = line.split('\t')
                lastname = info[0]
                linestore = [line]
            else:
                linestore.append(line)
            if line == '':
                break
    ChimericSamFile.close()
    OutputFile.close()

class PredictionDataset(Dataset):
    def __init__(self, sequences, insert_positions):
        self.processed_sequences = []
        # 在初始化时完成所有序列的预处理
        for seq, pos in zip(sequences, insert_positions):
            processed_seq = self.preprocess(seq, pos)
            self.processed_sequences.append(processed_seq)
        self.processed_sequences = torch.stack(self.processed_sequences)

    def __len__(self):
        return len(self.processed_sequences)

    def __getitem__(self, idx):
        return self.processed_sequences[idx]

    def preprocess(self, sequence, insert_position):
        # 在指定位置插入字符 'H'
        modified_sequence = sequence[:insert_position] + 'H' + sequence[insert_position:]
         # 计算需要补充的N的数量
        target_length = 101
        current_length = len(modified_sequence)
        if current_length < target_length:
            padding_needed = target_length - current_length
            left_padding = padding_needed // 2
            right_padding = padding_needed - left_padding
            modified_sequence = 'N' * left_padding + modified_sequence + 'N' * right_padding
        # 将序列转换为数值表示
        numeric_sequence = np.array([int(c) for c in modified_sequence.upper().replace('A', '0')
                                                                        .replace('T', '1')
                                                                        .replace('C', '2')
                                                                        .replace('G', '3')
                                                                        .replace('H', '5')
                                                                        .replace('N', '4')])
        return torch.from_numpy(numeric_sequence).long()

def convert_checkpoint(old_weight_file, new_weight_file):
    """转换旧的checkpoint格式到新的格式"""
    import numpy
    import sys
    # 临时添加别名
    sys.modules['numpy._core'] = numpy
    
    try:
        # 加载旧的checkpoint
        checkpoint = torch.load(old_weight_file, map_location='cpu')
        
        # 只保存必要的状态字典
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            new_checkpoint = checkpoint['model_state_dict']
        else:
            new_checkpoint = checkpoint
            
        # 使用新格式保存
        torch.save(new_checkpoint, new_weight_file)
        return True
    except Exception as e:
        error(f"Error converting checkpoint: {str(e)}")
        return False
    finally:
        # 清理临时别名
        if 'numpy._core' in sys.modules:
            del sys.modules['numpy._core']

def predict(csv_file, model, weight_file, output_file):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"using device: {device}")
    
    try:
        # 添加必要的monkey patch
        import numpy as np
        import sys
        
        # 添加必要的属性
        np.object = object
        np.bool = bool
        np.float = float
        np.int = int
        np._reconstruct = np.core.multiarray._reconstruct
        
        # 添加必要的模块别名
        sys.modules['numpy._core'] = np
        sys.modules['numpy._core.multiarray'] = np.core.multiarray
        sys.modules['numpy.core.multiarray'] = np.core.multiarray
        
        try:
            # 加载模型权重
            checkpoint = torch.load(weight_file, map_location=device, weights_only=False)
            
            # 从checkpoint中获取状态字典
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
                
            # 检查是否需要处理多GPU权重
            is_parallel = any(k.startswith('module.') for k in state_dict.keys())
            model_has_module = hasattr(model, 'module')

            if is_parallel and not model_has_module:
                new_state_dict = {k[7:]: v for k, v in state_dict.items()}
                log("Converting multi-GPU weights to single GPU format")
            elif not is_parallel and model_has_module:
                new_state_dict = {f'module.{k}': v for k, v in state_dict.items()}
                log("Converting single GPU weights to multi-GPU format")
            else:
                new_state_dict = state_dict
                
            # 加载权重
            model.load_state_dict(new_state_dict)
            model = model.to(device)
            model.eval()
            log("Model loaded successfully")
            
        finally:
            # 清理临时别名
            for module_name in ['numpy._core', 'numpy._core.multiarray', 
                              'numpy.core.multiarray']:
                if module_name in sys.modules:
                    del sys.modules[module_name]
                    
    except Exception as e:
        error(f"Error loading model weights: {str(e)}")
        traceback.print_exc()
        return False

    try:
        # 读取CSV文件并确保正确处理数据类型
        data = pd.read_csv(csv_file, sep='\t')
        
        # 确保V19和V20列存在
        if 'V19' not in data.columns or 'V20' not in data.columns:
            error("Required columns 'V19' or 'V20' not found in input file")
            return
            
        # 转换数据类型
        sequences = [str(seq) for seq in data['V19'].values]
        insert_positions = [int(pos) for pos in data['V20'].values]
    except FileNotFoundError:
        error(f"Input file '{csv_file}' does not exist")
        return
    except Exception as e:
        error(f"Error reading CSV file: {str(e)}")
        traceback.print_exc()
        return

    try:
        # 创建数据集和数据加载器
        dataset = PredictionDataset(sequences, insert_positions)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

        probabilities_class0 = []
        probabilities_class1 = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(device)
                outputs = model(batch)
                probabilities = torch.softmax(outputs, dim=1)
                probabilities_class0.extend(probabilities[:, 0].cpu().numpy())
                probabilities_class1.extend(probabilities[:, 1].cpu().numpy())
                
    except RuntimeError as e:
        error(f"Error during prediction: {str(e)}")
        error("Please check if input data format matches model expectations")
        traceback.print_exc()
        return
    except Exception as e:
        error(f"Unknown error during prediction: {str(e)}")
        traceback.print_exc()
        return

    try:
        # 保存预测结果
        data['Probability_noise'] = probabilities_class0
        data['Probability_known'] = probabilities_class1
        data.to_csv(output_file, index=False, sep='\t')
        log(f"Prediction completed, results saved to: {output_file}")
        return True  # 添加返回值表示预测成功
        
    except Exception as e:
        error(f"Error saving prediction results: {str(e)}")
        traceback.print_exc()
        return False  # 添加返回值表示保存失败

def finalize_res(result_file, gene_posfile, outfil_epath, gtf_file_dir, cutoff, potine_anno='', filter_psudo_lnc=False, filter_no_approvoption_chr=True, redo=False):
    # 检查所有输出文件
    output_files = [
        outfil_epath + '.tsv',
        outfil_epath + '.canonical.tsv', 
        outfil_epath + '.low.cutoff.tsv'
    ]
    done_flag = outfil_epath + '.done'
    
    # 检查是否所有文件都存在且非空
    all_files_exist = all(os.path.exists(f) for f in output_files)
    all_files_nonempty = all(os.path.getsize(f) > 0 for f in output_files if os.path.exists(f))
    
    if os.path.exists(done_flag) and all_files_exist and all_files_nonempty and not redo:
        log('All output files exist and are non-empty, skipping...')
        return

    gtf_file = open(gtf_file_dir)
    gtf_line = gtf_file.readlines()
    gtf_file.close()
    # 构建基因位置索引
    gene_index = build_gene_index(gtf_file_dir)
    # trimmedfile = outfil_epath + '.fail', 'w'
    # totalfile = outfil_epath + '.total', 'w'
    genedic = {}
    exondic = {}
    annotgene = {}
    f_num = 0
    for line in gtf_line:
        if line.startswith('#'):
            continue
        info = line.split('\t')
        start = int(info[3])
        end = int(info[4])
        strand = info[6]
        geneinfo = info[8].split('; ')
        genename = ''
        for item in geneinfo:
            if item.startswith('gene_name'):
                genename = item[11:-1]
                break
        if genename == '':
            for item in geneinfo:
                if item.startswith('gene_id'):
                    genename = item[9:-1]
        if info[2] == 'exon':
            if genename != '':
                if genename not in exondic:
                    exondic[genename] = []
                exondic[genename].append([start, end, strand, info[2]])
        if info[2] == 'CDS':
            if genename != '':
                if genename not in exondic:
                    exondic[genename] = []
                exondic[genename].append([start, end, strand, info[2]])
        if info[2] == 'gene':
            annotgene[genename] = [[start, end, strand, info[2]]]
    for key in annotgene:
        if key not in exondic:
            exondic[key] = annotgene[key]
    linecount = 0
    gene_pos_dir,inter_gene_pos_dir = gene_posfile
    gene_posfile = open(gene_pos_dir)
    gene_line = gene_posfile.readlines()
    gene_posfile.close()
    for idx in range(len(gene_line)):
        line = gene_line[idx]
        linecount += 1
        info = line.rstrip().split('\t')
        gene_name = info[0]
        if gene_name not in genedic:
            # gene_name: linecount, chr, start, end, type
            genedic[gene_name] = [linecount, info[1], int(info[2]), int(info[3]), info[4]]
    if filter_psudo_lnc:
        for line in gene_line:
            info = line.rstrip().split('\t')
            if info[0] not in genedic:
                genedic[info[0]] = [linecount, info[1], int(info[2]), int(info[3]), info[4]]
            else:
                if 'pseudogene' not in genedic[info[0]][4] or 'rRNA' not in genedic[info[0]][4]:
                    genedic[info[0]][4] = info[4]
    posdict = {}
    out_res = []
    result_file = pd.read_csv(result_file, sep='\t')
    if 'Probability_noise' in result_file.columns:
        total_len = len(result_file)
        result_file = result_file[result_file['Probability_noise'] < 0.8]
        # 打印 噪声概率小于0.6的行数
        log(f"filter by model: {total_len - len(result_file)}")

 
    result_file['SpliceType1'] = ''
    result_file['SpliceType2'] = ''
    result_file['JuncionType'] = 'intergenic'
    result_file['Direct1'] = 'NA'
    result_file['Direct2'] = 'NA'
    result_file['Strand1'] = 'NA'
    result_file['Strand2'] = 'NA'
    result_file['V4'].astype(int)
    result_file['V6'].astype(int)
    result_file['V9'].astype(str)
    result_file['V10'].astype(str)
    result_file['V7'].astype(str)
    result_file['V8'].astype(str)
    result_file['V13'].astype(float)
    result_file['V14'].astype(float)
    # Index(['V1 name', 'V2', 'V3', 'V4 junc', 'V5', 'V6 spanning', 'V7 chr1', 'V8 chr2', 'V9pos', 'V10pos', 'V11',
    #        'V12', 'V13gc', 'V14gc', '[V15exp1]', '[V16exp2]', 'V17', 'V18', 'V19', 'V20', 'V21st1',
    #        'V22st2', 'V23', 'V24', 'V25', 'V26', 'droped', 'totalreadcount',
    #        'brkpt_entropy', 'filter', 'FusionName', 'Position1', 'Position2'],
    #       dtype='object')
    for idx, info in result_file.iterrows():
        genes = info['FusionName'].split('::')
        if filter_psudo_lnc and genes[0] in genedic and genes[1] in genedic and ('pseudogene' in genedic[genes[0]][4] or 'pseudogene' in genedic[genes[1]][4]):
            f_num += 1
            continue
        elif genes[0] in genedic and genes[1] in genedic and ('rRNA' in genedic[genes[0]][4] or 'rRNA' in genedic[genes[1]][4]):
            f_num += 1
            continue
        junctionread = int(info['V4'])
        discordant = int(info['V6'])
        chr1 = str(info['V7'])
        chr2 = str(info['V8'])
        pos1 = int(info['V9'])
        pos2 = int(info['V10'])
        # if str(pos1) in ['179085891', '93668804']:
        #     print()
        direct1,direct2 = info['V21'],info['V22']
        fstrand1,fstrand2 = info['V23'],info['V24']
        posdict[pos1 + pos2] = 1
        gene_list1 = gene_names_at_locus(gene_index,chr1, pos1)
        gene_list2 = gene_names_at_locus(gene_index,chr2, pos2)

        if filter_no_approvoption_chr and ((chr1.find('MT') > -1 or chr1.find('GL') > -1 or chr2.find('MT') > -1 or chr2.find('GL') > -1) or
                genes[0].find('MT-') > -1 or genes[1].find('MT-') > -1 or (genes[0].find('CT') > -1 and genes[0].find('-') > -1 and genes[0].find('.') > -1) or (
                        genes[1].find('CT') > -1 and genes[1].find('-') > -1 and genes[1].find('.') > -1)) or (genes[1].find('HLA')> -1 or genes[0].find('HLA')> -1):
            f_num += 1
            # print('filter by filter_no_approvoption_chr')
            continue
        # if discordant / junctionread > 10:
        #     print('filter by discordant / junctionread')
        #     f_num += 1
        #     continue
        if genes[0] in genedic and genes[1] in genedic and (genedic[genes[0]][1] == genedic[genes[1]][1] and (not (genedic[genes[0]][2] > genedic[genes[1]][3] or genedic[genes[1]][2] > genedic[genes[0]][3])) or genes[0] == genes[1]) and abs(pos1-pos2)<2000 :
            f_num += 1
            # print('filter by cover gene')
            continue
        if genes[0] in genedic and genes[1] in genedic and genedic[genes[0]][1] == genedic[genes[1]][1] and abs(pos1 - pos2) < 20000 and junctionread < 100 and info['FusionName'].find('IGH') == -1:
            f_num += 1
            # print('filter by too near fusion')
            continue
        anno_splice1 = dict()
        gstrand1, this_direct1 = 'NA', 'NA'
        for gene_name in gene_list1:
            try:
                this_strand1 = exondic[gene_name][0][2]
                for item in exondic[gene_name]:
                    this_strand1 = item[2]
                    if 'splice-site' in info['SpliceType1']:
                        break
                    if direct1 == this_strand1:
                        this_direct1 = 'downstream'
                    else:
                        this_direct1 = 'upstream'
                    if item[1] - 2 <= pos1 <= item[1] + 2 or item[0] - 2 <= pos1 <= item[0] + 2:
                        info['SpliceType1'] = item[3] + '/splice-site'
                        genes[0] = gene_name
                        anno_splice1[this_strand1] = (gene_name, info['SpliceType1'])
                        gstrand1 = this_strand1
                        break
                    if pos1 - 100 <= item[1] and item[0] <= pos1 + 100:
                        info['SpliceType1'] = item[3]
                        gstrand1 = this_strand1
                else:
                    if info['SpliceType1'] == '':
                        info['SpliceType1'] = 'intron'
                        if direct1 == this_strand1:
                            this_direct1 = 'downstream'
                        else:
                            this_direct1 = 'upstream'
            except KeyError:
                info['SpliceType1'] = 'intron'
                continue

        anno_splice2 = dict()
        gstrand2, this_direct2 = 'NA', 'NA'
        for gene_name in gene_list2:
            try:
                this_strand2 = exondic[gene_name][0][2]
                for item in exondic[gene_name]:
                    this_strand2 = item[2]
                    if 'splice-site' in info['SpliceType2']:
                        break
                    if direct2 == this_strand2:
                        this_direct2 = 'downstream'
                    else:
                        this_direct2 = 'upstream'
                    if item[1] - 5 <= pos2 <= item[1] + 5 or item[0] - 5 <= pos2 <= item[0] + 5:
                        info['SpliceType2'] = item[3] + '/splice-site'
                        genes[1] = gene_name
                        anno_splice2[this_strand2] = (gene_name, info['SpliceType2'])
                        gstrand2 = this_strand2
                        break
                    if pos2 - 100 <= item[1] and item[0] <= pos2 + 100:
                        info['SpliceType2'] = item[3]
                        gstrand2 = this_strand2

                else:
                    if info['SpliceType2'] == '':
                        info['SpliceType2'] = 'intron'
                        if direct2 == this_strand2:
                            this_direct2 = 'downstream'
                        else:
                            this_direct2 = 'upstream'
            except KeyError:
                info['SpliceType2'] = 'intron'
                continue
        if genes[0] == genes[1]:
            for key,(name1, type1) in anno_splice1.items():
                for key,(name2, type2) in anno_splice2.items():
                    if name1 != name2:
                        genes[0] = name1
                        genes[1] = name2
            else:
                f_num += 1
                continue
        # strands1, strands2
        # direct1 = 'downstream' if direct1 == '+' else 'upstream' # direct1: + num+ , - num- 如果都为intron则拒绝标记，如果一个为intron一个为exon则以exon为准，两个exon要注意额外检查
        # direct2 = 'downstream' if direct2 == '+' else 'upstream'
        try:
            gstrand1 = gstrand1 if gstrand1 != 'NA' else exondic[genes[0]][0][2]
        except KeyError:
            gstrand1 = gstrand2 if gstrand2 != 'NA' else '+'
        try:
            gstrand2 = gstrand2 if gstrand2 != 'NA' else exondic[genes[1]][0][2]
        except KeyError:
            gstrand2 = gstrand1 if gstrand1 != 'NA' else '+'

        if this_direct1 == this_direct2 and this_direct1!= 'NA':
            this_direct2 = 'upstream' if this_direct2 == 'downstream' else 'downstream'
        elif this_direct1 == 'NA' and this_direct2 != 'NA':
            this_direct1 = 'upstream' if this_direct2 == 'downstream' else 'downstream'
        elif this_direct2 == 'NA' and this_direct1 != 'NA':
            this_direct2 = 'upstream' if this_direct1 == 'downstream' else 'downstream'
        elif this_direct1 == 'NA' and this_direct2 == 'NA':
            this_direct1, this_direct2 = 'upstream', 'downstream'
            info['filter'] = info['filter']+'strandless,' if str(info['filter']) != 'nan' else 'strandless'


        if ((fstrand1 != gstrand1 and fstrand2!= gstrand2) or
                ('intergenic' in genes[0] and fstrand2!= gstrand2) or
                ('intergenic' in genes[1] and fstrand1 != gstrand1)): # 同时不等，交换取反
            this_direct1, this_direct2 = this_direct2, this_direct1
            genes[0], genes[1] = genes[1], genes[0]
            info['V13'], info['V14'] = info['V14'], info['V13']
            info['V15'], info['V16'] = info['V16'], info['V15']
            info['Position1'], info['Position2'] = info['Position2'], info['Position1']
            info['V19'] = reverse_complement(info['V19'])
            info['V20'] = len(info['V19']) - int(info['V20'])
            info['SpliceType2'], info['SpliceType1'] = info['SpliceType1'], info['SpliceType2']
            temp = fstrand1 # 交换 同时取反
            fstrand1 = '-' if fstrand2=='+' else '+'
            fstrand2 = '-' if temp=='+' else '+'
            gstrand1, gstrand2 = gstrand2, gstrand1

        # 如果正负都有，则标注给相同的方向，如果发生冲突，则优先标注给边界，然后exon，然后intron
        if this_direct2 == 'upstream': # 矫正到正确的方向
            info['V13'], info['V14'] = info['V14'], info['V13']
            info['V15'], info['V16'] = info['V16'], info['V15']
            info['Position1'], info['Position2'] = info['Position2'], info['Position1']
            info['SpliceType2'], info['SpliceType1'] = info['SpliceType1'], info['SpliceType2']
            info['V19'] = reverse_complement(info['V19'])
            info['V20'] = len(info['V19']) - int(info['V20'])
            gstrand1, gstrand2 = gstrand2, gstrand1
            fstrand1, fstrand2 = fstrand2, fstrand1
            this_direct1, this_direct2 = this_direct2, this_direct1
            genes[0], genes[1] = genes[1], genes[0]


        info['FusionName'] = genes[0] + '::' + genes[1]
        info['Strand1'] = f"{fstrand1}/{gstrand1}"
        info['Strand2'] = f"{fstrand2}/{gstrand2}"
        info['Direct1'] = this_direct1
        info['Direct2'] = this_direct2


        b_count = [1 for i in (info['SpliceType1'], info['SpliceType2']) if 'splice-site' in i]
        info['JuncionType'] = 'canonical' if len(b_count) == 2 else 'partial' if len(b_count) == 1 else 'non-canonical'

        if junctionread + discordant < 2:  # len(b_count) < 2 and
            f_num += 1
            continue
        out_res.append(info)

    trimmed_res = pd.DataFrame(out_res)

    # trimmed_res = trimmed_res[trimmed_res['JuncionType']]

    allresult = pd.DataFrame({
        'FusionID': [],
        'FusionName': [],
        'Gene1': [],
        'Gene2': [],
        'JunctionReadCount': [],
        'SpanningFragCount': [],
        'Position1': [],
        'Position2': [],
        'FusionType': [],
        'Strand1(Fusion/Gene)': [],
        'Strand2(Fusion/Gene)': [],
        'Direct1': [],
        'Direct2': [],
        'GeneCoverage1': [],
        'GeneCoverage2': [],
        'SpliceType1': [],
        'SpliceType2': [],
        'BrkptEntropy': [],
        'GC1': [],
        'GC2': [],
        'Filter': [],
        'ReadSeq': [],
        'BrkptInReadSeq': [],
        'NoiseProb': []
    })
    if len(trimmed_res) == 0:
        allresult.to_csv(outfil_epath + '.tsv', sep='\t', index=False)
        return
    # map_dic = {'+/-':'21','-/+':'12','+/+':'22','-/-':'11','+/.':'20','-/.':'10'}
    map_dic = {'+/-':'00','-/+':'00','+/+':'22','-/-':'11','+/.':'00','-/.':'00'}
    temp = pd.DataFrame()
    pos1_df = trimmed_res['Position1'].str.partition(':')
    pos2_df = trimmed_res['Position1'].str.partition(':')

    temp['Position1']= pos1_df[0]  + (pos1_df[2].astype(int)// 4).astype(str)  + trimmed_res['Strand1'].map(map_dic).astype(str)
    temp['Position2']= pos2_df[0]  + (pos2_df[2].astype(int)// 4).astype(str)  + trimmed_res['Strand2'].map(map_dic).astype(str)
    temp['FusionName_combined'] = np.where((pos1_df[0] < pos2_df[0]) | ((pos1_df[0] == pos2_df[0]) & (pos1_df[2] < pos2_df[2])),temp['Position1']+temp['Position2'],temp['Position2']+temp['Position1'])

    allresult['FusionID'] = temp['FusionName_combined']
    allresult['FusionName'] = trimmed_res['FusionName']
    allresult['Gene1'] = trimmed_res['FusionName'].str.split('::').str[0]
    allresult['Gene2'] = trimmed_res['FusionName'].str.split('::').str[1]
    allresult['Position1'] = trimmed_res['Position1']
    allresult['Position2'] = trimmed_res['Position2']
    allresult['JunctionReadCount'] = trimmed_res['V4'].astype(int)
    allresult['SpanningFragCount'] = trimmed_res['V6'].astype(int)
    allresult['Strand1(Fusion/Gene)'] = trimmed_res['Strand1']
    allresult['Strand2(Fusion/Gene)'] = trimmed_res['Strand2']
    allresult['Direct1'] = trimmed_res['Direct1']
    allresult['Direct2'] = trimmed_res['Direct2']
    allresult['FusionType'] = trimmed_res['JuncionType']
    allresult['BrkptEntropy'] = trimmed_res['brkpt_entropy'].astype(float)
    allresult['GeneCoverage1'] = trimmed_res['V15'].str[1:-1]
    allresult['GeneCoverage2'] = trimmed_res['V16'].str[1:-1]
    allresult['SpliceType1'] = trimmed_res['SpliceType1'].fillna('intergenic').replace('', 'intergenic').str.lower()
    allresult['SpliceType2'] = trimmed_res['SpliceType2'].fillna('intergenic').replace('', 'intergenic').str.lower()
    allresult['GC1'] = trimmed_res['V13']
    allresult['GC2'] = trimmed_res['V14']
    allresult['Filter'] = trimmed_res['filter']
    allresult['ReadSeq'] = trimmed_res['V19']
    allresult['BrkptInReadSeq'] = trimmed_res['V20']
    if 'Probability_noise' in trimmed_res.columns:
        allresult['NoiseProb'] = trimmed_res['Probability_noise']
    allresult = allresult.sort_values(by='JunctionReadCount', ascending=False)

    # 确保Filter列是字符串类型，避免类型不匹配错误
    allresult['Filter'] = allresult['Filter'].fillna('').astype(str)
    
    # log(f"     ---- not inst region: {f_num}")
    # 过滤出 FusionType 为 'canonical' 且 GC 含量不在正常范围的行
    mask1 = ((allresult['Position1'].str.contains('GL')) | (allresult['Position2'].str.contains('GL')) | (allresult['Position1'].str.contains('MT')) | (allresult['Position1'].str.contains('MT')))
    to_drop3 = allresult[mask1].copy()
    to_drop3['Filter'] = to_drop3['Filter'].astype(str) + 'not inst region;'
    allresult = allresult[~mask1]
    log(f"     ---- not inst region: {len(to_drop3)}")
    
    # 去除同源结果中不显著的结果
    mask2 = (allresult['Gene1'].str[:3] == allresult['Gene2'].str[:3]) & (allresult['Filter'].str.contains('small'))
    to_drop4 = allresult[mask2].copy()
    to_drop4['Filter'] = to_drop4['Filter'].astype(str) + 'homologous;'
    allresult = allresult[~mask2]
    log(f"     ---- homologous: {len(to_drop4)}")
    

    normal_gc_range = (0.25, 0.85)
    mask3 = ~(allresult['FusionType'] == 'canonical') & ~((allresult['GC1'] >= normal_gc_range[0]) &
                       (allresult['GC1'] <= normal_gc_range[1]) &
                       (allresult['GC2'] >= normal_gc_range[0]) &
                       (allresult['GC2'] <= normal_gc_range[1])) & (allresult['BrkptEntropy'] >= 1.5)
    to_drop1 = allresult[mask3].copy()
    to_drop1['Filter'] = to_drop1['Filter'].astype(str) + 'abnormal gc;'
    log(f"     ---- abnormal gc: {len(to_drop1)}")
    
    allresult['BrkptPercent'] = (allresult['BrkptInReadSeq'] / allresult['ReadSeq'].str.len() * 100).round(1)
    
    mask4 = (allresult['BrkptPercent'] < 15) | (allresult['BrkptPercent'] > 85) & (allresult['JunctionReadCount'] >= 7)
    to_drop2 = allresult[mask4].copy()
    to_drop2['Filter'] = to_drop2['Filter'].astype(str) + 'small anchor;'
    log(f"     ---- small anchor: {len(to_drop2)}")
    
    # non-canonical
    mask5 = (((allresult['BrkptPercent'] > 70) | (allresult['BrkptPercent'] < 30)) & (allresult['JunctionReadCount'] <=2) &(allresult['FusionType'] == 'non-canonical'))
    to_drop5 = allresult[mask5].copy()
    to_drop5['Filter'] = to_drop5['Filter'].astype(str) + 'imbalance breakpoint;'
    log(f"     ---- imbalance breakpoint: {len(to_drop5)}")
        
    # 将直接删除改为在Filter列中添加标记
    mask6 = ~(allresult['FusionType'] == 'canonical') & (allresult['JunctionReadCount'] + allresult['SpanningFragCount'] < cutoff)
    mask7 = (allresult['FusionType'] == 'canonical') & (allresult['JunctionReadCount'] + allresult['SpanningFragCount'] < cutoff/5)

    # 标记低覆盖
    allresult.loc[mask6, 'Filter'] = allresult.loc[mask6, 'Filter'].astype(str) + 'low evidence;'
    allresult.loc[mask7, 'Filter'] = allresult.loc[mask7, 'Filter'].astype(str) + 'low evidence;'


    # 合并所有需要丢弃的结果
    todrop = pd.concat([to_drop1, to_drop2, to_drop3, to_drop4, to_drop5], axis=0)
    log(f"total filtered: {len(todrop)}")
    
    # 记录被标记的行数
    num_marked = sum(mask6) + sum(mask7)
    log(f"mark as low evidence: {num_marked}")
    
    if potine_anno != '': # 蛋白功能注释
        allresult = anno_domain(allresult, gff3=potine_anno)
    # 从allresult中删除掉todrop
    allresult = allresult[~allresult['FusionID'].isin(todrop['FusionID'])]
    
    cnno_res = allresult[allresult['FusionType'] == 'canonical']
    allresult.to_csv(outfil_epath + '.tsv', sep='\t', index=False)
    cnno_res.to_csv(outfil_epath + '.canonical.tsv', sep='\t', index=False)
    todrop.to_csv(outfil_epath + '.discard.tsv', sep='\t', index=False)
    # 创建完成标记文件            
    with open(done_flag, 'w') as f:
        f.write('done')
    log(f'detected candidate: {len(allresult)}')

def calc_filter(dir_filtered, res_out, rpkm_dir, black='', redo=False):
    done_flag = res_out + '.done'
    try:
        size = os.path.getsize(res_out)
    except Exception:
        size = 0
    if os.path.exists(done_flag) and os.path.exists(res_out) and not redo and size > 0:
        log('standard file exists, skip')
        return True
    log('Start Main filter!')
    if black != '':
        pos_set, not_inst_region = get_black_list(black)
    filtered = 0

    def gene_promising_filter(gene, pos, thiscount): 
        # if not FilteringSwitch:
        #     return True
        max = 0
        for item in fusion_gene_record[gene]:
            max = item[1] if item[1] > max else max
        # thres = sum/len(fusion_gene_record[gene])
        for item in fusion_gene_record[gene]:
            if abs(item[0] - pos) < 5:  # if the distance between two clusters is less than 5
                if thiscount <= max * 0.3 and item[2] >= 3:  # if the count of this cluster is less than 30% of the sum of all clusters and the count of this cluster is greater than 3
                    return False
                return True
        return False
        # 原始数据保存在 data 变量中

    exp_df = pd.read_csv(rpkm_dir, sep='\t', header=None).set_index(0).T[1:]
    unique_cols = exp_df.columns.unique()
    main_dir = os.path.dirname(os.path.dirname(dir_filtered))
    if len(unique_cols) != len(exp_df.columns):
        exp_df = exp_df.loc[:, ~exp_df.columns.duplicated()]
        error(f"warning: Gene name are not unique, some Gene will be omitted.")
    exp_dic_s = exp_df.to_dict()
    try:
        data_filtered = pd.read_csv(dir_filtered, sep='\t', header=None)
    except pd.errors.EmptyDataError:
        log("No fusion events detected in the analysis.")
        # Return False to signal that CRATE should stop
        return False
    num_cols = data_filtered.shape[1]
    col_names = [f'V{i + 1}' for i in range(num_cols)]
    data_filtered.columns = col_names
    droped = np.zeros(data_filtered.shape[0], dtype=int)  # data_filtered['droped'] = droped
    datajunc = [0] * data_filtered.shape[0]
    filter = [''] * data_filtered.shape[0]
    dataentropy = [0] * data_filtered.shape[0]
    exp1 = np.zeros(data_filtered.shape[0], dtype=float)  # data_raw['droped'] = droped
    exp2 = np.zeros(data_filtered.shape[0], dtype=float)  # data_raw['droped'] = droped
    # 这里删除了表达值过低的样本 junc + spanning < 2
    for i in range(data_filtered.shape[0]):
        try:
            junc = int(data_filtered.iloc[i, 3][1:-1])  #
            spanning = int(data_filtered.iloc[i, 5])
            gene1 = data_filtered.iloc[i, 0]
            gene2 = data_filtered.iloc[i, 1]
        except ValueError: # todo 当两个intergenic存在时，会出现这个问题
            continue
        if junc + spanning < 2:  # 如果junc最大值小于2 #或样本数小于2 or spanning == 0
            droped[i] = 1
            filtered += 1
            continue
        # 这里过滤了基因表达过低的样本
        gene1expr = float(exp_dic_s[gene1][2]) if gene1 in exp_dic_s else 0
        gene2expr = float(exp_dic_s[gene2][2]) if gene2 in exp_dic_s else 0
        if min(gene1expr, gene2expr) ==0 and junc > 2:
            droped[i] = 1
            filtered += 1
            continue
        # 这里过滤了anchor太近的样本
        datajunc[i] = junc
        exp1[i], exp2[i] = gene1expr, gene2expr
        anchor = int(data_filtered.iloc[i, 19])
        read_len = len(data_filtered.iloc[i, 18])

        entropy = calculate_entropy(str(data_filtered.iloc[i, 18])[anchor - 15:anchor + 15])
        if entropy < 1.75:
            filter[i] += 'low entropy;' if 'low entropy' not in filter[i] else ''
        dataentropy[i] = entropy

    data_filtered.iloc[:, 3] = datajunc
    data_filtered['droped'] = droped  # 第一次添加droped列
    data_filtered['host1'] = exp1
    data_filtered['host2'] = exp2
    data_filtered['brkpt_entropy'] = dataentropy
    data_filtered['filter'] = filter
    data_filtered = data_filtered[data_filtered['droped'] == 0]  # total 887
    data_filtered.index = np.arange(1, len(data_filtered) + 1)

    lastpos1 = []
    lastpos2 = []
    cluster = {}
    filtered_pre = filtered
    with tqdm(total=data_filtered.shape[0]) as pbar:
        for i in range(data_filtered.shape[0]):  # 遍历data_filtered的行
            chr1 = data_filtered.iloc[i, 6]
            chr2 = data_filtered.iloc[i, 7]
            idx1 = int(data_filtered.iloc[i, 8])
            idx2 = int(data_filtered.iloc[i, 9])
            pos1 = f"{chr1}:{idx1}"
            pos2 = f"{chr2}:{idx2}"
            gene1 = data_filtered.iloc[i, 0]
            gene2 = data_filtered.iloc[i, 1]
            if black != '':
                # pos_set, not_inst_region[chr]:[(p1,p2),...]
                find = False
                if chr1 in not_inst_region and chr2 in not_inst_region:
                    for region in not_inst_region[chr1]:
                        if region[0] - 2 <= idx1 <= region[1] + 2:
                            find = True
                            break
                    if find:
                        find = False
                        for region in not_inst_region[chr2]:
                            if region[0] - 2 <= idx2 <= region[1] + 2:
                                find = True
                                break
                        if find:
                            filtered += 1
                            continue
                find = False
                if chr1 + '\t' + chr2 in pos_set:
                    for region in pos_set[chr1 + '\t' + chr2]:
                        if region[0] - 1 <= idx1 <= region[0] + 1 and region[1] -1 <= idx2 <= region[1] + 1:
                            find = True
                            break
                elif chr2 + '\t' + chr1 in pos_set:
                    for region in pos_set[chr2 + '\t' + chr1]:
                        if region[0] - 1 <= idx2 <= region[0] + 1 and region[1] - 1 <= idx1 <= region[1] + 1:
                            find = True
                            break
                if find:
                    filtered += 1
                    continue
            # 这里过滤了距离太近的样本
            if data_filtered.iloc[i, 6] == data_filtered.iloc[i, 7] and abs(data_filtered.iloc[i, 9] - data_filtered.iloc[i, 8]) < 20000:
                filter[i] += f'read_through < 20000;' if 'read_through' not in filter[i] else ''
            # 改为在高表达中选择 高表达:spanning > host
            for k in range(len(lastpos1)):
                if pos1 == lastpos1[k] and pos2 == lastpos2[k]:
                    key = f'{pos1}_{pos2}'
                    break
                elif (pos1 == lastpos2[k] and pos2 == lastpos1[k]):
                    key = f'{pos2}_{pos1}'
                    break
            else:
                key = f'{pos1}_{pos2}'  # 新的key
                # 重复的key 添加到cluster
            if key not in cluster:
                cluster[key] = []
                lastpos1.append(pos1)
                lastpos2.append(pos2)
                if len(lastpos1) > 100:
                    lastpos1 = lastpos1[1:101]
                    lastpos2 = lastpos2[1:101]
            cluster[key].append((data_filtered.iloc[i]))  # 559
            pbar.update(1)
    if black!='':
        log(f'black_list filtered: {filtered - filtered_pre}')
    temp_select_list = []
    pos_record = {}
    pair_record = {}
    fusion_gene_record = {}
    for _, info in cluster.items():
        max_split = max([x.iloc[3] for x in info])
        max_spanning = max([x.iloc[5] for x in info if x.iloc[3] == max_split])
        max_expr = max([float(x['host1']) + float(x['host2']) for x in info if x.iloc[5] == max_spanning])
        fin = []
        for row in info:
            # 保留每个簇最大的spanning值，如果spanning值相同则选择表达值最大的
            if (float(row['host1']) + float(row['host2'])) == max_expr:
                lens = len(row.iloc[0] + row.iloc[1])
                fin.append((lens, row))
        fin.sort(key=lambda x: x[0])  # 如果表达值相同则选择基因名字短的
        row = fin[0][1]
        temp_select_list.append(row)
        gene1 = row.iloc[0]
        gene2 = row.iloc[1]
        junction = int(row.iloc[3])
        pos1 = f"{row.iloc[6]}:{row.iloc[8]}"
        pos2 = f"{row.iloc[7]}:{row.iloc[9]}"
        loc1 = row.iloc[8]
        loc2 = row.iloc[9]
        key = f'{pos1}--{pos2}'
        if key not in pos_record:  # 统计每个基因临近的junction数
            pos_record[key] = 0
        if gene1 not in fusion_gene_record:
            fusion_gene_record[gene1] = [[loc1, junction, 1]]
            pair_record[gene1] = {gene2}
        else:
            near = False
            pair_record[gene1].add(gene2)
            for i in range(len(fusion_gene_record[gene1])):
                if abs(fusion_gene_record[gene1][i][0] - loc1) <= 5:
                    near = True
                    fusion_gene_record[gene1][i][1] += junction
                    fusion_gene_record[gene1][i][2] = len(pair_record[gene1])
                    break
            if not near:
                fusion_gene_record[gene1].append([loc1, junction, 1])
        if gene2 not in fusion_gene_record:
            fusion_gene_record[gene2] = [[loc2, junction, 1]]
            pair_record[gene2] = {gene1}
        else:
            near = False
            pair_record[gene2].add(gene1)
            for i in range(len(fusion_gene_record[gene2])):
                if abs(fusion_gene_record[gene2][i][0] - loc2) <= 5:
                    near = True
                    fusion_gene_record[gene2][i][1] += junction
                    fusion_gene_record[gene2][i][2] = len(pair_record[gene2])
                    break
            if not near:
                fusion_gene_record[gene2].append([loc2, junction, 1])
    data_filtered = pd.DataFrame(temp_select_list)  # 578-->559
    # data_filtered.to_csv('/data1/wwx/sim101/SRR534293/cat_se_dump/tempfiles/second_drop_dump_pos.csv')
   
    out_f = []  # 聚类的一个簇中(距离<5)如果一个基因的junction数过多(>3)，且当前junction数占比小于0.4，则过滤掉
    for i, line in data_filtered.iterrows():
        junc = int(line.iloc[3])
        gene1 = line.iloc[0]
        gene2 = line.iloc[1]
        pos1 = int(line.iloc[8])
        pos2 = int(line.iloc[9])
        gene1main = gene1.split('-')[0]
        gene2main = gene2.split('-')[0]
        if gene_promising_filter(gene1, pos1, junc) and gene_promising_filter(gene2, pos2, junc) and gene1main != gene2main:
            out_f.append(line)
    data_filtered = pd.DataFrame(out_f)  # 559-->526
    # data_filtered.to_csv('/data1/wwx/sim101/SRR534293/cat_se_dump/tempfiles/third_drop_promising_exp.csv',index=False)

    data_filtered.index = np.arange(0, len(data_filtered))
    # 加一个标志位
    totalnumfusion = len(data_filtered.index)

    pos1 = [''] * totalnumfusion
    pos2 = [''] * totalnumfusion
    fusioncandidate = [''] * totalnumfusion
    for i in range(totalnumfusion):
        fusioncandidate[i] = f"{data_filtered.iloc[i, 0]}::{data_filtered.iloc[i, 1]}"
        pos1[i] = f"{data_filtered.iloc[i, 6]}:{data_filtered.iloc[i, 8]}"
        pos2[i] = f"{data_filtered.iloc[i, 7]}:{data_filtered.iloc[i, 9]}"
    data_filtered['FusionName'] = fusioncandidate
    data_filtered['Position1'] = pos1
    data_filtered['Position2'] = pos2
    log(f'total filtered : {filtered}')
    if data_filtered.shape[0] > 0:
        data_filtered.to_csv(res_out, sep='\t', index=False)
            # 创建完成标记文件            
        with open(done_flag, 'w') as f:
            f.write('done')
        return True
    else:
        log(f'no fusion found after all filters')
        return False


def get_black_list(in_black_list):
    bl_set, bl_region = {}, {}
    if in_black_list.endswith('.gz'):
        file = gzip.open(in_black_list, 'rt')
    else:
        file = open(in_black_list, 'r')
    files = file.readlines()
    file.close()
    with tqdm(total=len(files)) as pbar:
        for line in files:
            if line.startswith('#'):
                continue
            info = line.strip().split('\t')
            if len(info) == 2 and 'not_both_spliced' in info[1]:  # read_through,filter_spliced, R
                chrom = info[0].split(':')[0]
                region = info[0].split(':')[1].split('-')
                if chrom not in bl_region:
                    bl_region[chrom] = [(int(region[0]), int(region[1]))]
                else:
                    bl_region[chrom].append((int(region[0]), int(region[1])))
            if len(info) == 2 and ':' in info[1]:
                if '-' not in info[1]:
                    chrom1 = info[0].split(':')[0]
                    pos1 = info[0].split(':')[1]
                    chrom2 = info[1].split(':')[0]
                    pos2 = info[1].split(':')[1]
                    key = chrom1 + '\t' + chrom2
                    rev_key = chrom2 + '\t' + chrom1
                    if key not in bl_set:
                        bl_set[key] = [(int(pos1), int(pos2))]
                    elif key in bl_set:
                        bl_set[key].append((int(pos1), int(pos2)))
                    elif rev_key in bl_set:
                        bl_set[rev_key].append((int(pos2), int(pos1)))
                # else:
                # chrom1 = info[0].split(':')[0]
                # region1 = info[0].split(':')[1].split('-')
                # chrom2 = info[1].split(':')[0]
                # region2 = info[1].split(':')[1].split('-')
                # key = chrom1+'\t'+chrom2
                # rev_key = chrom2+'\t'+chrom1
                # if key not in bl_db_region:
                #     bl_db_region[key] = [(int(region1[0]), int(region1[1]), int(region2[0]), int(region2[1]))]
                # elif key in bl_db_region:
                #     bl_db_region[key].append((int(region1[0]), int(region1[1]), int(region2[0]), int(region2[1])))
                # elif rev_key in bl_db_region:
                #     bl_db_region[rev_key].append((int(region2[0]), int(region2[1]), int(region1[0]), int(region1[1])))
            pbar.update(1)
        for k, v in bl_region.items():
            bl_region[k] = list(set(v))
    # bl_region[chrom] = [(region[0], region[1])] bl_db_region[key] = [(region1[0], region1[1], region2[0], region2[1])]  # bl_set chr1:pos1,chr2:pos2
    return bl_set, bl_region

def parse_gff3_file(gff3_file):
    with open(gff3_file, 'r') as file:
        annotations = {}
        for line in file:
            if line.startswith('#'):
                continue
            fields = line.strip().split('\t')
            if len(fields) < 9:
                continue
            chromosome = fields[0]
            annotation = fields[2]
            start = int(fields[3])
            end = int(fields[4])
            strand = fields[6]
            # 'Name=Serpentine type 7TM GPCR chemoreceptor Srsx;color=#00FF00;gene_id=ENSG00000186092;gene_name=OR4F5;protein_domain_id=PF10320'
            desc = fields[8].split(';')[0].split('=')[1]
            if chromosome not in annotations:
                annotations[chromosome] = []
            annotations[chromosome].append({
                'start': start,
                'end': end,
                'strand': strand,
                'annotation': annotation + ':' + desc
            })
    return annotations
def anno_domain(allresult, gff3='./protein_domains_hg19_hs37d5_GRCh37_v2.4.0.gff3'):


    def find_gff3_annotation(chromosome, position,  annotations):
        # Load the GFF3 file and parse the annotations

        # Find annotations in the specified chromosome
        chromosome_annotations = annotations.get(chromosome, [])
        # Find the annotation that contains or is closest to the given position
        closest_annotation = None
        closest_distance = float('inf')
        for annotation in chromosome_annotations:
            start = annotation['start']
            end = annotation['end']
            if start <= position <= end:
                # Found an annotation that contains the position
                return annotation, 0
            else:
                # Calculate the distance to the closest annotation
                distance = min(abs(position - start), abs(position - end))
                if distance < closest_distance:
                    closest_distance = distance
                    closest_annotation = annotation
        # If no annotation contains the position, return the closest annotation
        return closest_annotation, closest_distance

    # allresult = pd.read_csv(csv, sep='\t')
    # Iterate over the positions in allresult and add GFF3 annotations
    annotations = parse_gff3_file(gff3)
    allresult['Position1_domain'] = ''
    allresult['Position2_domain'] = ''
    for i, row in allresult.iterrows():
        position1 = row['Position1']
        chromosome, position = tuple(position1.split(':'))
        # Find the GFF3 annotation for Position1
        annotation, dist = find_gff3_annotation(chromosome, int(position),  annotations)
        if annotation is not None and dist < 100:
            relative_position = int(position) - annotation['start']
            prop,anno_strand = 1.0, ''
            if annotation['start'] <= int(position) <= annotation['end']:
                anno_strand = "inside"
                if annotation['strand'] == '+':
                    prop = abs(annotation['end'] - int(position)) / annotation['end'] - annotation['start'] if annotation['end'] - annotation['start'] >abs(annotation['end'] - int(position)) else 1
                else:
                    prop = abs(annotation['start'] - int(position)) / annotation['end'] - annotation['start'] if annotation['end'] - annotation['start'] >abs(annotation['start'] - int(position)) else 1
            elif relative_position > 0:
                anno_strand = "upstream" if annotation['strand'] == '+' else 'downstream'
            elif relative_position < 0:
                anno_strand = "upstream" if annotation['strand'] == '+' else 'downstream'
            if annotation['start'] == int(position) or int(position) == annotation['end']:
                anno_strand = 'at'
            allresult.at[i, 'Position1_domain'] = f"{abs(relative_position)}bp_{anno_strand}:{annotation['annotation']}({prop:.0%})"

        position2 = row['Position2']
        # Repeat the same steps for Position2
        chromosome, position = tuple(position2.split(':'))
        annotation, dist = find_gff3_annotation(chromosome, int(position), annotations)
        if annotation is not None and dist < 100:
            relative_position = int(position) - annotation['start']
            anno_strand = ''
            prop = 1.0
            if annotation['start'] <= int(position) <= annotation['end']:
                anno_strand = "inside"
                if annotation['strand'] == '+':
                    prop = abs(annotation['end'] - int(position)) / annotation['end'] - annotation['start'] if annotation['end'] - annotation['start'] >abs(annotation['end'] - int(position)) else 1
                else:
                    prop = abs(annotation['start'] - int(position)) / annotation['end'] - annotation['start'] if annotation['end'] - annotation['start'] >abs(annotation['start'] - int(position)) else 1
            elif relative_position > 0:
                anno_strand = "upstream" if annotation['strand'] == '+' else 'downstream'
            elif relative_position < 0:
                anno_strand = "upstream" if annotation['strand'] == '+' else 'downstream'
            if annotation['start'] == int(position) or int(position) == annotation['end']:
                anno_strand = 'at'
            allresult.at[i, 'Position2_domain'] = f"{abs(relative_position)}bp_{anno_strand}:{annotation['annotation']}({prop:.2%})"
    return allresult

def visualize_fusion_results(fusion_results_file, output_html, gtf_file=None, reference_genome=None):
    """
    Create visualization for fusion results
    
    Args:
        fusion_results_file: Path to fusion results TSV file
        output_html: Path to output HTML file
        gtf_file: Path to GTF annotation file (optional)
        reference_genome: Path to reference genome FASTA (optional)
    
    Returns:
        True if visualization was created successfully, False otherwise
    """
    try:
        from visualization import create_fusion_visualization
        return create_fusion_visualization(
            fusion_results_file, output_html, gtf_file, reference_genome
        )
    except ImportError as e:
        print(f"Error importing visualization module: {e}")
        return False
    except Exception as e:
        print(f"Error creating visualization: {e}")
        return False

if __name__ == '__main__':
    print('reading csv')
    # fusion_support_junction('/data1/wwx/sim101/sim1/cat_se/firstmap/Chimeric.anno.sam','/data1/wwx/sim101/sim1/cat_se/firstmap/fusion_support1.txt')
    c_samfile = '/data1/wwx/sim101/sim1/cat_se/firstmap/Chimeric.anno.sam'
    # outfile =
    # gtffile =
    # anno_samfile(c_samfile, outfile, gtffile)
    out_pos_txt = '/data0/wwx/sim101/sim1/cat_se/firstmap/fusion_support.txt'
    # anno_domain('/data1/wwx/sim101/SRR534293/cat_se/chimeric_result.canonical.tsv')
    # anno = parse_gff3_file('data/protein_domains_hg19_hs37d5_GRCh37_v2.4.0.gff3') # todo
    '''print()
    sorted_list = [1, 3, 5, 7, 9]
    target_value = 4
    insert_position = binary_search_inter(sorted_list, target_value)
    print(f'The value {target_value} should be inserted at index {insert_position}.')'''
    # df = pd.read_csv(out_pos_txt, sep='\t')
    # df.columns = ['Gene1', 'Gene2', 'S', 'S+', 'chr1', 'chr2', 'J: position+softclip','read_id']
    # df.to_csv('/data0/wwx/sim101/sim1/cat_se/firstmap/fusion.csv')

    # fusion_score = "/data0/wwx/sim101/sim1/cat_se/firstmap/fusion_score.txt"
    # fusion_score = "/data0/wwx/sim101/sim1/cat_se/firstmap/mid_res.txt"
    # df = pd.read_csv(fusion_score, sep='\t',header=None)
    #
    # df.columns = ['Gene1', 'Gene2'] + [f'V{i}' for i in range(len(df.columns) - 2)]
    # df.to_csv('/data0/wwx/sim101/sim1/cat_se/firstmap/mid_res.csv')
    # print('done')
    # map_filter()
    fasta_file = "/data1/wwx/ref_genome_species_raw/human/GRCh37_hg19/Homo_sapiens.GRCh37.dna.primary_assembly.fa"
    chromosome = "2"
    start_pos = 1000
    end_pos = 1050


    def get_sequence_from_fasta(fasta_file, chromosome, start_pos, end_pos):
        fasta = pysam.FastaFile(fasta_file)
        sequence = fasta.fetch(chromosome, start_pos, end_pos)
        fasta.close()
        return sequence
    sequence = get_sequence_from_fasta(fasta_file, chromosome, start_pos, end_pos)
    print(sequence)


def predict_with_crate_model(csv_file, model, output_file, device='cpu'):
    """
    Predict chimeric junctions using CRATe foundation model
    
    Args:
        csv_file: Input CSV/TSV file with columns V19 (sequence) and V20 (junction position)
        model: Loaded CRATe model
        output_file: Output file path for predictions
        device: Device to run inference ('cpu' or 'cuda')
    """
    import pandas as pd
    import torch
    from tqdm import tqdm
    
    log(f"Starting prediction with CRATe model on {device}")
    
    try:
        # Read input data
        data = pd.read_csv(csv_file, sep='\t')
        
        if 'V19' not in data.columns or 'V20' not in data.columns:
            error("Required columns 'V19' or 'V20' not found in input file")
            return False
        
        sequences = [str(seq) for seq in data['V19'].values]
        insert_positions = [int(pos) for pos in data['V20'].values]
        
        log(f"Processing {len(sequences)} sequences")
        
    except Exception as e:
        error(f"Error reading input file: {str(e)}")
        return False
    
    try:
        # Token mapping for CRATe model
        token_map = {
            'A': 0, 'a': 0,
            'T': 1, 't': 1, 'U': 1, 'u': 1,
            'C': 2, 'c': 2,
            'G': 3, 'g': 3,
            'N': 4, 'n': 4,
            'H': 5, 'h': 5  # Junction marker
        }
        
        probabilities_class0 = []
        probabilities_class1 = []
        
        # Process in batches
        batch_size = 64
        model.eval()
        
        with torch.no_grad():
            for i in tqdm(range(0, len(sequences), batch_size), desc="Predicting"):
                batch_seqs = sequences[i:i+batch_size]
                batch_pos = insert_positions[i:i+batch_size]
                
                # Encode sequences
                batch_tokens = []
                for seq, pos in zip(batch_seqs, batch_pos):
                    # Add junction marker at position
                    seq_with_marker = seq[:pos] + 'H' + seq[pos:]
                    
                    # Tokenize
                    tokens = [token_map.get(c, 4) for c in seq_with_marker]
                    
                    # Pad or truncate to 101
                    if len(tokens) < 101:
                        tokens = tokens + [4] * (101 - len(tokens))
                    elif len(tokens) > 101:
                        # Center around junction marker
                        h_pos = tokens.index(5) if 5 in tokens else 50
                        start = max(0, h_pos - 50)
                        tokens = tokens[start:start+101]
                        if len(tokens) < 101:
                            tokens = tokens + [4] * (101 - len(tokens))
                    
                    batch_tokens.append(tokens)
                
                # Convert to tensor
                batch_tensor = torch.tensor(batch_tokens, dtype=torch.long).to(device)
                
                # Predict
                outputs = model(batch_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                
                probabilities_class0.extend(probabilities[:, 0].cpu().numpy())
                probabilities_class1.extend(probabilities[:, 1].cpu().numpy())
        
        log(f"Prediction completed for {len(sequences)} sequences")
        
    except Exception as e:
        error(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    try:
        # Save predictions
        data['prob_artifact'] = probabilities_class0
        data['prob_authentic'] = probabilities_class1
        data.to_csv(output_file, sep='\t', index=False)
        
        log(f"Predictions saved to: {output_file}")
        
        # Print statistics
        authentic_count = sum(1 for p in probabilities_class1 if p > 0.5)
        log(f"Predicted {authentic_count}/{len(sequences)} as authentic chimeric junctions")
        
        return True
        
    except Exception as e:
        error(f"Error saving predictions: {str(e)}")
        return False
