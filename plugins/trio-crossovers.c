/* The MIT License

   Copyright (c) 2024-2026 Kartik Chundru

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.

 */

/*
    Detect meiotic crossovers in the gametes transmitted from parents to their
    children.

    The unit of analysis is a parent together with all of their children present
    in the VCF. At each site where the parent is heterozygous, the genotypes of
    the child and (if available) of the other parent tell which of the two
    parental alleles was transmitted:

        parent 0|1, other parent 0/0, child 0/1  ->  the second haplotype (allele 1)
        parent 0|1, other parent 0/1, child 0/0  ->  the first haplotype (allele 0)
        parent 0|1, other parent 0/1, child 0/1  ->  uninformative
        parent 0|1, other parent 1/1, child 0/0  ->  Mendelian error

    The phase of the child is never used. For K children the hidden state of the
    HMM consists of K+1 bits:

        v_k .. which of the true haplotypes of the parent was transmitted to the
               k-th child. A flip of the bit is a crossover in the meiosis which
               produced the child, P = 0.5*(1-exp(-2*rate*distance))
        o   .. orientation of the phased genotypes in the VCF with respect to the
               true haplotypes. A flip of the bit is a phase switch error in the
               parent, P = switch rate. The orientation is unconstrained between
               phase sets and at unphased sites.

    and the observed transmitted VCF haplotype of the k-th child is v_k^o, with
    a per-site error probability to tolerate genotyping errors and gene
    conversions. The most likely sequence of states is found using the Viterbi
    algorithm. Because the transition probabilities factorize over the bits, one
    step costs O((K+1)*2^(K+1)) rather than O(4^(K+1)).

    What can be learned depends on the data:
        - one child, phased parent: every change of the transmitted haplotype is
          reported as a crossover. Phase switch errors in the parent cannot be
          told apart from crossovers
        - one child, unphased parent: nothing can be inferred
        - two children, unphased parent: crossovers are detected as changes in
          the haplotype sharing of the siblings but cannot be assigned to one of
          them
        - two children and phased parent, or three and more children: crossovers
          are assigned to the child and switch errors in the parent are recognised
          as such, because they appear in all children at once
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <math.h>
#include <inttypes.h>
#include <strings.h>
#include <unistd.h>
#include <htslib/hts.h>
#include <htslib/vcf.h>
#include <htslib/kstring.h>
#include <htslib/kseq.h>
#include "bcftools.h"

#define MAX_CHILDREN 12     // the memory required is nsites * 2^(nchildren+2) bytes per chromosome

typedef struct
{
    hts_pos_t pos;
    int32_t block;          // phase set of the parental genotype, -1 if unphased
    uint16_t has, val;      // bitmask of informative children; and the VCF haplotype they received
}
site_t;

typedef struct
{
    int smpl, other;        // VCF sample index of the child and of the other parent (-1 if not available)
    uint32_t ninf, nphased, ndisc, nmerr, nco, namb;
}
child_t;

typedef struct
{
    int smpl, is_father;
    int nchild;
    child_t *child;
    site_t *site;
    int nsite, msite;
    uint32_t nsite_tot, nswitch;
}
parent_t;

typedef struct
{
    char *fname;            // file name template, can contain the string {CHROM}
    int n, m;
    hts_pos_t *pos;
    double *cm;
}
gmap_t;

typedef struct
{
    int n, phased;          // ploidy (0 for missing) and phase
    int a[2];
}
gt_t;

typedef struct
{
    int argc;
    char **argv;
    bcf_hdr_t *hdr;
    parent_t *parent;
    int nparent, *smpl2parent;
    int32_t *gt_arr, *ps_arr;
    int mgt_arr, mps_arr, prev_rid, has_ps, ignore_phase;
    double rec_rate, err_rate, switch_rate;
    double *score;          // Viterbi work arrays
    uint16_t *src, *bptr, *path;
    int *flip;
    double *cm;             // genetic position of the sites
    gmap_t gmap[2];         // genetic map for transmissions from mothers [0] and fathers [1]
    size_t mbptr;
    int mpath;
}
args_t;

static args_t args;

const char *about(void)
{
    return "Detect crossovers in the gametes transmitted from parents to children.\n";
}

const char *usage(void)
{
    return
        "\n"
        "About: Detect meiotic crossovers in the gametes transmitted from parents to their\n"
        "   children. At sites where a parent is heterozygous, the genotypes of the trio\n"
        "   determine which of the two parental haplotypes was transmitted to the child and\n"
        "   a HMM finds the positions where the transmitted haplotype changes. The phase of\n"
        "   the children is not used. The phase of the parents is required when the parent\n"
        "   has a single child in the VCF; note that in such case phase switch errors in the\n"
        "   parent are indistinguishable from crossovers and are reported as such. With two\n"
        "   or more children, crossovers are found from the haplotype sharing of siblings,\n"
        "   the parents need not be phased and switch errors are reported separately.\n"
        "   See the output header for the description of the output.\n"
        "\n"
        "Usage: bcftools +trio-crossovers [General Options] -- [Plugin Options]\n"
        "Options:\n"
        "   run \"bcftools plugin\" for a list of common options\n"
        "\n"
        "Plugin options:\n"
        "   -e, --error-rate FLOAT    Probability that a transmitted allele is determined\n"
        "                               incorrectly at a site [1e-2]\n"
        "   -m, --genetic-map FILE    Genetic map, either with the three columns \"pos, chr, cM\"\n"
        "                               (SHAPEIT, THORIN; one file per chromosome) or the four\n"
        "                               columns \"chr, id, cM, pos\" (PLINK). The string {CHROM}\n"
        "                               in the file name is replaced with the chromosome name\n"
        "       --map-father FILE     Sex-specific genetic maps to use instead of -m for the\n"
        "       --map-mother FILE       paternal and maternal transmissions\n"
        "   -p, --ped FILE            PED file, the columns 2-4 are sample, father, mother.\n"
        "                               Parents with children from several partners and duos\n"
        "                               with one parent missing are supported.\n"
        "   -r, --rec-rate FLOAT      Crossover rate per base pair, used where no genetic map\n"
        "                               is available [1e-8]\n"
        "   -s, --switch-rate FLOAT   Phase switch error rate per heterozygous site in phased\n"
        "                               parents with two or more children [1e-3]\n"
        "   -u, --unphased            Ignore the phase of the parents\n"
        "\n"
        "Examples:\n"
        "   bcftools +trio-crossovers file.bcf -- -p file.ped\n"
        "\n"
        "   # Use genetic maps split by chromosome, such as those distributed with SHAPEIT or THORIN\n"
        "   bcftools +trio-crossovers file.bcf -- -p file.ped -m maps/{CHROM}.b38.gmap.gz\n"
        "\n"
        "   # Use only well-called biallelic SNVs\n"
        "   bcftools +trio-crossovers -i 'TYPE=\"snp\" && N_ALT=1 && FILTER=\"PASS\"' file.bcf -- -p file.ped\n"
        "\n";
}

static void add_child(args_t *args, int iparent, int is_father, int ichild, int iother)
{
    if ( args->smpl2parent[iparent] < 0 )
    {
        args->smpl2parent[iparent] = args->nparent++;
        args->parent = (parent_t*) realloc(args->parent, sizeof(*args->parent)*args->nparent);
        if ( !args->parent ) error("Out of memory\n");
        parent_t *par = &args->parent[args->nparent-1];
        memset(par, 0, sizeof(*par));
        par->smpl = iparent;
        par->is_father = is_father;
    }
    parent_t *par = &args->parent[args->smpl2parent[iparent]];
    if ( par->is_father != is_father )
        error("The sample \"%s\" is listed both as a father and as a mother\n", bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,iparent));
    int i;
    for (i=0; i<par->nchild; i++)
        if ( par->child[i].smpl==ichild ) error("The sample \"%s\" is listed twice in the PED file\n", bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,ichild));
    if ( par->nchild >= MAX_CHILDREN )
        error("Too many children of \"%s\", at most %d are supported\n", bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,iparent), MAX_CHILDREN);
    par->nchild++;
    par->child = (child_t*) realloc(par->child, sizeof(*par->child)*par->nchild);
    if ( !par->child ) error("Out of memory\n");
    child_t *child = &par->child[par->nchild-1];
    memset(child, 0, sizeof(*child));
    child->smpl  = ichild;
    child->other = iother;
}

static void parse_ped(args_t *args, char *fname)
{
    htsFile *fp = hts_open(fname, "r");
    if ( !fp ) error("Could not read: %s\n", fname);

    kstring_t str = {0,0,0};
    if ( hts_getline(fp, KS_SEP_LINE, &str) <= 0 ) error("Empty file: %s\n", fname);

    int i, nsmpl = bcf_hdr_nsamples(args->hdr);
    args->smpl2parent = (int*) malloc(sizeof(int)*nsmpl);
    for (i=0; i<nsmpl; i++) args->smpl2parent[i] = -1;

    int moff = 0, *off = NULL;
    do
    {
        if ( str.s[0]=='#' ) continue;
        int ncols = ksplit_core(str.s,0,&moff,&off);
        if ( !ncols ) continue;
        if ( ncols<4 ) error("Could not parse the ped file: %s\n", str.s);

        int child = bcf_hdr_id2int(args->hdr,BCF_DT_SAMPLE,&str.s[off[1]]);
        if ( child<0 ) continue;
        int father = bcf_hdr_id2int(args->hdr,BCF_DT_SAMPLE,&str.s[off[2]]);
        int mother = bcf_hdr_id2int(args->hdr,BCF_DT_SAMPLE,&str.s[off[3]]);
        if ( father>=0 && (father==child || father==mother) ) error("Could not parse the ped file, repeated sample: %s\n", &str.s[off[2]]);
        if ( mother==child ) error("Could not parse the ped file, repeated sample: %s\n", &str.s[off[3]]);
        if ( father>=0 ) add_child(args, father, 1, child, mother);
        if ( mother>=0 ) add_child(args, mother, 0, child, father);
    } while ( hts_getline(fp, KS_SEP_LINE, &str)>=0 );

    free(str.s);
    free(off);
    if ( hts_close(fp)!=0 ) error("[%s] Error: close failed .. %s\n", __func__,fname);
    if ( !args->nparent ) error("No parent-child pairs from %s are present in the VCF\n", fname);
}

static void gmap_destroy(gmap_t *gmap)
{
    free(gmap->fname);
    free(gmap->pos);
    free(gmap->cm);
}

static inline int is_number(const char *str)
{
    char *end;
    strtod(str,&end);
    return end!=str && !*end;
}

static inline const char *strip_chr(const char *chr)
{
    return strncasecmp(chr,"chr",3) ? chr : chr+3;
}

// Load the genetic map for a chromosome. If not available, the map is left
// empty and the constant recombination rate is used instead.
static void gmap_load(args_t *args, gmap_t *gmap, const char *chr)
{
    gmap->n = 0;
    if ( !gmap->fname ) return;

    kstring_t str = {0,0,0};
    htsFile *fp = NULL;
    char *tmpl = strstr(gmap->fname,"{CHROM}");
    if ( tmpl )
    {
        // try also with the "chr" prefix added or removed
        int i;
        for (i=0; i<2 && !fp; i++)
        {
            str.l = 0;
            kputsn(gmap->fname, tmpl - gmap->fname, &str);
            if ( i==0 ) kputs(chr, &str);
            else if ( !strncasecmp(chr,"chr",3) ) kputs(chr+3, &str);
            else ksprintf(&str, "chr%s", chr);
            kputs(tmpl+7, &str);
            if ( strstr(str.s,"://") || !access(str.s,R_OK) ) fp = hts_open(str.s, "r");
        }
        if ( !fp )
        {
            fprintf(stderr,"Warning: no genetic map for the chromosome %s (%s), using the rate %g per bp\n", chr,gmap->fname,args->rec_rate);
            free(str.s);
            return;
        }
    }
    else
    {
        fp = hts_open(gmap->fname, "r");
        if ( !fp ) error("Could not read: %s\n", gmap->fname);
    }

    int moff = 0, *off = NULL;
    int ret;
    while ( (ret = hts_getline(fp, KS_SEP_LINE, &str)) >= 0 )    // empty lines return 0
    {
        if ( str.s[0]=='#' ) continue;
        int ncols = ksplit_core(str.s,0,&moff,&off);
        if ( !ncols ) continue;
        char *pos_str, *cm_str;
        if ( ncols==3 )
        {
            if ( !tmpl ) error("The genetic map %s has three columns and is expected to be split by chromosome, with {CHROM} in the file name\n", gmap->fname);
            pos_str = &str.s[off[0]];
            cm_str  = &str.s[off[2]];
        }
        else if ( ncols==4 )
        {
            pos_str = &str.s[off[3]];
            cm_str  = &str.s[off[2]];
            if ( is_number(pos_str) && strcmp(strip_chr(chr),strip_chr(&str.s[off[0]])) ) continue;
        }
        else error("Could not parse the genetic map, expected three or four columns: %s\n", gmap->fname);
        if ( !is_number(pos_str) || !is_number(cm_str) )
        {
            if ( !gmap->n ) continue;   // header
            error("Could not parse the genetic map %s: %s %s\n", gmap->fname,pos_str,cm_str);
        }
        gmap->n++;
        hts_expand(hts_pos_t,gmap->n,gmap->m,gmap->pos);
        gmap->cm = (double*) realloc(gmap->cm, sizeof(double)*gmap->m);
        if ( !gmap->cm ) error("Out of memory\n");
        gmap->pos[gmap->n-1] = strtoll(pos_str,NULL,10) - 1;
        gmap->cm[gmap->n-1]  = strtod(cm_str,NULL);
        if ( gmap->n>1 && (gmap->pos[gmap->n-1] < gmap->pos[gmap->n-2] || gmap->cm[gmap->n-1] < gmap->cm[gmap->n-2]) )
            error("The genetic map is not sorted at %s:%s .. %s\n", chr,pos_str,gmap->fname);
    }
    if ( ret < -1 ) error("Error reading the genetic map %s\n", gmap->fname);
    free(off);
    free(str.s);
    if ( hts_close(fp)!=0 ) error("[%s] Error: close failed .. %s\n", __func__,gmap->fname);
    if ( gmap->n<2 )
    {
        fprintf(stderr,"Warning: no genetic map for the chromosome %s (%s), using the rate %g per bp\n", chr,gmap->fname,args->rec_rate);
        gmap->n = 0;
    }
}

// Genetic position in cM, linearly interpolated. The constant recombination
// rate is used outside of the map
static double gmap_pos2cm(args_t *args, gmap_t *gmap, hts_pos_t pos)
{
    double cm_per_bp = 100*args->rec_rate;
    if ( !gmap->n ) return pos*cm_per_bp;
    if ( pos <= gmap->pos[0] ) return gmap->cm[0] - (gmap->pos[0] - pos)*cm_per_bp;
    if ( pos >= gmap->pos[gmap->n-1] ) return gmap->cm[gmap->n-1] + (pos - gmap->pos[gmap->n-1])*cm_per_bp;
    int lo = 0, hi = gmap->n-1;     // pos[lo] < pos <= pos[hi]
    while ( hi-lo > 1 )
    {
        int mid = (lo+hi)/2;
        if ( gmap->pos[mid] < pos ) lo = mid;
        else hi = mid;
    }
    return gmap->cm[lo] + (gmap->cm[hi] - gmap->cm[lo]) * (pos - gmap->pos[lo]) / (gmap->pos[hi] - gmap->pos[lo]);
}

static void print_header(args_t *args)
{
    int i;
    printf("# This file was produced by: bcftools +trio-crossovers(%s+htslib-%s)\n", bcftools_version(),hts_version());
    printf("# The command line was:\tbcftools +trio-crossovers %s", args->argv[0]);
    for (i=1; i<args->argc; i++) printf(" %s",args->argv[i]);
    printf("\n#\n");
    printf("# CO, crossover in the gamete transmitted from the parent to the child. The crossover occurred between\n");
    printf("#   the positions Beg and End, the closest flanking informative sites. The columns nLeft and\n");
    printf("#   nRight give the number of informative sites supporting the haplotype segment to the left and right,\n");
    printf("#   up to the next crossover or the chromosome end. Crossovers supported by few sites and pairs of nearby\n");
    printf("#   crossovers are likely genotyping artefacts or gene conversions and should be filtered. When the parent\n");
    printf("#   has only one child, phase switch errors in the parent appear as crossovers. When the crossover cannot\n");
    printf("#   be assigned to one of two siblings, both are listed in the Child column. The columns cMLeft and cMRight\n");
    printf("#   give the genetic length of the flanking segments.\n");
    printf("# CO\t[2]Chrom\t[3]Beg\t[4]End\t[5]Child\t[6]Parent\t[7]Role\t[8]nLeft\t[9]nRight\t[10]cMLeft\t[11]cMRight\n");
    printf("# IBD, segment of the parental haplotype inherited by the child, delimited by crossovers. Haplotype is 1 or 2\n");
    printf("#   for the first or second allele of the phased genotypes of the parent (up to phase switch errors). For\n");
    printf("#   unphased parents the labels are arbitrary, but siblings with the same label share the haplotype\n");
    printf("#   identical by descent. The coordinates are the first and last informative site of the segment.\n");
    printf("# IBD\t[2]Chrom\t[3]Beg\t[4]End\t[5]Child\t[6]Parent\t[7]Role\t[8]Haplotype\t[9]nSites\t[10]cM\n");
    printf("# SW, phase switch error in the phased genotypes of the parent between the sites Beg and End, detected\n");
    printf("#   as a change of the transmitted haplotype which occurs in all children at once\n");
    printf("# SW\t[2]Chrom\t[3]Beg\t[4]End\t[5]Parent\t[6]Role\n");
    printf("# SMPL, per child and parent summary: the number of informative sites; informative sites at which the\n");
    printf("#   parent was phased; sites discordant with the inferred haplotype (genotyping errors, gene conversions);\n");
    printf("#   Mendelian errors at sites heterozygous in the parent; crossovers assigned to the child; and crossovers\n");
    printf("#   which could not be assigned to one of two siblings\n");
    printf("# SMPL\t[2]Child\t[3]Parent\t[4]Role\t[5]nInformative\t[6]nPhased\t[7]nDiscordant\t[8]nMendelErr\t[9]nCrossovers\t[10]nAmbiguous\n");
    printf("# PAR, per parent summary\n");
    printf("# PAR\t[2]Parent\t[3]Role\t[4]nChildren\t[5]nSites\t[6]nPhaseSwitches\n");
}

int init(int argc, char **argv, bcf_hdr_t *in, bcf_hdr_t *out)
{
    memset(&args,0,sizeof(args_t));
    args.argc   = argc; args.argv = argv;
    args.prev_rid = -1;
    args.hdr = in;
    args.rec_rate    = 1e-8;
    args.err_rate    = 1e-2;
    args.switch_rate = 1e-3;
    char *ped_fname = NULL, *tmp, *map_fname[3] = {NULL,NULL,NULL};
    static struct option loptions[] =
    {
        {"ped",required_argument,NULL,'p'},
        {"rec-rate",required_argument,NULL,'r'},
        {"error-rate",required_argument,NULL,'e'},
        {"switch-rate",required_argument,NULL,'s'},
        {"unphased",no_argument,NULL,'u'},
        {"genetic-map",required_argument,NULL,'m'},
        {"map-father",required_argument,NULL,1},
        {"map-mother",required_argument,NULL,2},
        {0,0,0,0}
    };
    int c;
    while ((c = getopt_long(argc, argv, "?hp:r:e:s:um:",loptions,NULL)) >= 0)
    {
        switch (c)
        {
            case 'p': ped_fname = optarg; break;
            case 'u': args.ignore_phase = 1; break;
            case 'm': map_fname[0] = optarg; break;
            case  1 : map_fname[1] = optarg; break;
            case  2 : map_fname[2] = optarg; break;
            case 'r':
                args.rec_rate = strtod(optarg,&tmp);
                if ( *tmp || tmp==optarg || args.rec_rate<=0 || args.rec_rate>=0.5 ) error("Could not parse: -r %s\n", optarg);
                break;
            case 'e':
                args.err_rate = strtod(optarg,&tmp);
                if ( *tmp || tmp==optarg || args.err_rate<=0 || args.err_rate>=0.5 ) error("Could not parse: -e %s\n", optarg);
                break;
            case 's':
                args.switch_rate = strtod(optarg,&tmp);
                if ( *tmp || tmp==optarg || args.switch_rate<0 || args.switch_rate>0.5 ) error("Could not parse: -s %s\n", optarg);
                break;
            case 'h':
            case '?':
            default: error("%s", usage()); break;
        }
    }
    if ( !ped_fname ) error("Expected the -p option\n");
    if ( bcf_hdr_id2int(in,BCF_DT_ID,"GT")<0 ) error("The FORMAT/GT tag is not present in the VCF\n");
    int ps_id = bcf_hdr_id2int(in,BCF_DT_ID,"PS");
    if ( ps_id>=0 && bcf_hdr_idinfo_exists(in,BCF_HL_FMT,ps_id) && bcf_hdr_id2type(in,BCF_HL_FMT,ps_id)==BCF_HT_INT ) args.has_ps = 1;
    parse_ped(&args, ped_fname);
    if ( map_fname[1] || map_fname[0] ) args.gmap[1].fname = strdup(map_fname[1] ? map_fname[1] : map_fname[0]);
    if ( map_fname[2] || map_fname[0] ) args.gmap[0].fname = strdup(map_fname[2] ? map_fname[2] : map_fname[0]);
    args.score = (double*) malloc(sizeof(double)<<(MAX_CHILDREN+1));
    args.src   = (uint16_t*) malloc(sizeof(uint16_t)<<(MAX_CHILDREN+1));
    print_header(&args);
    return 1;
}

static inline void parse_genotype(gt_t *gt, int32_t *ptr, int ngt)
{
    int i;
    gt->n = 0;
    gt->phased = 0;
    for (i=0; i<ngt; i++)
    {
        if ( ptr[i]==bcf_int32_vector_end ) break;
        if ( bcf_gt_is_missing(ptr[i]) ) { gt->n = 0; return; }
        gt->a[i] = bcf_gt_allele(ptr[i]);
        gt->n++;
    }
    if ( gt->n==2 && bcf_gt_is_phased(ptr[1]) ) gt->phased = 1;
}

// Which haplotype of a heterozygous parent could have been transmitted to the
// child: 1 first, 2 second, 3 either (uninformative), 0 none (Mendelian error)
static inline int transmitted_haplotype(gt_t *par, gt_t *oth, gt_t *chi)
{
    int i,j, mask = 0;
    if ( chi->n==1 )
    {
        // haploid child, e.g. chrX in males. Informative only when it is clear
        // which parent the single copy comes from
        if ( oth->n==2 ) return 3;
        for (i=0; i<2; i++)
            if ( par->a[i]==chi->a[0] ) mask |= 1<<i;
        return mask;
    }
    for (i=0; i<2; i++)
    {
        int p = par->a[i];
        if ( !oth->n )
        {
            if ( p==chi->a[0] || p==chi->a[1] ) mask |= 1<<i;
            continue;
        }
        for (j=0; j<oth->n; j++)
        {
            int q = oth->a[j];
            if ( (p==chi->a[0] && q==chi->a[1]) || (p==chi->a[1] && q==chi->a[0]) ) mask |= 1<<i;
        }
    }
    return mask;
}

static inline int popcount16(uint32_t x)
{
    int n = 0;
    while ( x ) { x &= x-1; n++; }
    return n;
}

// One Viterbi step for a single bit of the state, the transition probabilities
// factorize over the bits. src[] keeps track of the state at the previous site.
static inline void viterbi_bit(double *score, uint16_t *src, int nstate, int bit, double lstay, double lflip)
{
    int x, mask = 1<<bit;
    for (x=0; x<nstate; x++)
    {
        if ( x & mask ) continue;
        int y = x|mask;
        double a = score[x], b = score[y];
        uint16_t sa = src[x], sb = src[y];
        if ( b+lflip > a+lstay ) { score[x] = b+lflip; src[x] = sb; } else score[x] = a+lstay;
        if ( a+lflip > b+lstay ) { score[y] = a+lflip; src[y] = sa; } else score[y] = b+lstay;
    }
}

// Children with the transmitted allele discordant with the HMM state
static inline uint32_t discordant(site_t *site, int state, int nchild)
{
    uint32_t all = (1u<<nchild) - 1;
    uint32_t mm  = ((state & all) ^ site->val) & site->has;
    if ( site->block >= 0 ) return (state>>nchild)&1 ? mm^site->has : mm;
    // unphased, either orientation is possible
    uint32_t mm2 = mm ^ site->has;
    return popcount16(mm2) < popcount16(mm) ? mm2 : mm;
}

static void flush_parent(args_t *args, parent_t *par)
{
    if ( !par->nsite ) return;

    const char *chr = bcf_hdr_id2name(args->hdr, args->prev_rid);
    const char *par_name = bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,par->smpl);
    const char *role = par->is_father ? "father" : "mother";
    site_t *site = par->site;
    int nsite = par->nsite, nchild = par->nchild;
    int i,j,k;

    int use_orient = 0;
    for (i=0; i<nsite; i++)
        if ( site[i].block>=0 ) { use_orient = 1; break; }
    int nstate = 1<<(nchild+use_orient);
    uint32_t all = (1u<<nchild) - 1;

    if ( nsite > args->mpath )
    {
        args->mpath = nsite;
        args->path = (uint16_t*) realloc(args->path, sizeof(uint16_t)*args->mpath);
        args->flip = (int*) realloc(args->flip, sizeof(int)*args->mpath);
        args->cm   = (double*) realloc(args->cm, sizeof(double)*args->mpath);
        if ( !args->path || !args->flip || !args->cm ) error("Out of memory\n");
    }
    double *cm = args->cm;
    for (i=0; i<nsite; i++) cm[i] = gmap_pos2cm(args, &args->gmap[par->is_father], site[i].pos);
    if ( (size_t)nsite*nstate > args->mbptr )
    {
        args->mbptr = (size_t)nsite*nstate;
        free(args->bptr);
        args->bptr = (uint16_t*) malloc(sizeof(uint16_t)*args->mbptr);
        if ( !args->bptr ) error("Out of memory, could not allocate %zu bytes\n", sizeof(uint16_t)*args->mbptr);
    }
    double *score = args->score;
    uint16_t *src = args->src, *path = args->path;

    double lmatch = log(1-args->err_rate), lerr = log(args->err_rate);
    double lsw_stay = 0, lsw_flip = 0;
    int model_switches = nchild>1 && args->switch_rate>0 ? 1 : 0;
    if ( model_switches ) lsw_stay = log(1-args->switch_rate), lsw_flip = log(args->switch_rate);

    // Forward pass
    int prev_block = -1;
    for (i=0; i<nsite; i++)
    {
        int nobs = popcount16(site[i].has);
        if ( !i )
            for (j=0; j<nstate; j++) score[j] = 0;
        else
        {
            double rec = 0.5*(1 - exp(-0.02*(cm[i] - cm[i-1])));     // Haldane's map function
            if ( rec < 1e-12 ) rec = 1e-12;
            double lstay = log(1-rec), lflip = log(rec);
            for (j=0; j<nstate; j++) src[j] = j;
            for (k=0; k<nchild; k++) viterbi_bit(score,src,nstate,k,lstay,lflip);
            if ( site[i].block>=0 && prev_block>=0 )
            {
                if ( site[i].block!=prev_block ) viterbi_bit(score,src,nstate,nchild,0,0);  // new phase set, any orientation
                else if ( model_switches ) viterbi_bit(score,src,nstate,nchild,lsw_stay,lsw_flip);
            }
            memcpy(args->bptr + (size_t)i*nstate, src, sizeof(*src)*nstate);
        }
        if ( site[i].block>=0 ) prev_block = site[i].block;

        for (j=0; j<nstate; j++)
        {
            int nmm = popcount16(((j & all) ^ site[i].val) & site[i].has);
            if ( site[i].block>=0 )
            {
                if ( (j>>nchild)&1 ) nmm = nobs - nmm;
                score[j] += (nobs-nmm)*lmatch + nmm*lerr;
            }
            else
            {
                // unphased parent, marginalize over the orientation at this site
                double a = (nobs-nmm)*lmatch + nmm*lerr;
                double b = nmm*lmatch + (nobs-nmm)*lerr;
                double max = a > b ? a : b;
                score[j] += max + log(0.5*(exp(a-max) + exp(b-max)));
            }
        }
    }

    // Traceback
    int best = 0;
    for (j=1; j<nstate; j++)
        if ( score[j] > score[best] ) best = j;
    path[nsite-1] = best;
    for (i=nsite-1; i>0; i--) path[i-1] = args->bptr[(size_t)i*nstate + path[i]];

    // Phase switches in the parent
    if ( use_orient )
    {
        int prev_phased = -1;
        for (i=0; i<nsite; i++)
        {
            if ( site[i].block<0 ) continue;
            if ( prev_phased>=0 && site[i].block==site[prev_phased].block && ((path[i]^path[prev_phased])>>nchild)&1 )
            {
                printf("SW\t%s\t%"PRIhts_pos"\t%"PRIhts_pos"\t%s\t%s\n", chr,site[prev_phased].pos+1,site[i].pos+1,par_name,role);
                par->nswitch++;
            }
            prev_phased = i;
        }
    }

    // Crossovers
    for (k=0; k<nchild; k++)
    {
        child_t *child = &par->child[k];
        const char *child_name = bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,child->smpl);
        uint32_t mask = 1u<<k;

        // flip[] are indexes of sites preceded by a crossover in this child
        int nflip = 0, *flip = args->flip;
        for (i=0; i<nsite; i++)
        {
            if ( i && (path[i]^path[i-1]) & mask ) flip[nflip++] = i;
            if ( discordant(&site[i],path[i],nchild) & mask ) child->ndisc++;
        }
        // Sites which localize crossovers of this child: informative in the child
        // and, if the parent is not phased, also in at least one sibling
        #define LOCALIZES(site) (((site).has & mask) && ((site).block>=0 || ((site).has & ~mask)))

        // The orientation at the first phased site, so that the haplotype labels
        // correspond to the order of alleles in the phased parental genotypes
        int orient = 0;
        if ( use_orient )
            for (i=0; i<nsite; i++)
                if ( site[i].block>=0 ) { orient = (path[i]>>nchild)&1; break; }

        // The segments [ibeg,iend) are delimited by crossovers, reported are the
        // first and last informative site [ileft,iright]
        int iseg, prev_iright = 0, prev_n = 0;
        double prev_len = 0;
        for (iseg=0; iseg<=nflip; iseg++)
        {
            int ibeg = iseg ? flip[iseg-1] : 0;
            int iend = iseg < nflip ? flip[iseg] : nsite;
            int ileft = ibeg, iright = iend-1, n = 0;
            for (i=ibeg; i<iend; i++)
                if ( LOCALIZES(site[i]) ) n++;
            if ( n )
            {
                while ( !LOCALIZES(site[ileft]) ) ileft++;
                while ( !LOCALIZES(site[iright]) ) iright--;
            }
            double len = cm[iright] - cm[ileft];

            if ( iseg )
            {
                // With two siblings the crossover can be assigned to one of them
                // only if the parent is phased across the breakpoint
                int ambiguous = 0;
                if ( nchild==2 )
                {
                    int lblock = -1, rblock = -2;
                    for (i=ibeg-1; i>=0; i--)
                        if ( site[i].block>=0 ) { lblock = site[i].block; break; }
                    for (i=ibeg; i<nsite; i++)
                        if ( site[i].block>=0 ) { rblock = site[i].block; break; }
                    if ( lblock!=rblock ) ambiguous = 1;
                }

                printf("CO\t%s\t%"PRIhts_pos"\t%"PRIhts_pos"\t", chr,site[prev_iright].pos+1,site[ileft].pos+1);
                if ( ambiguous )
                {
                    printf("%s,%s", bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,par->child[0].smpl),bcf_hdr_int2id(args->hdr,BCF_DT_SAMPLE,par->child[1].smpl));
                    par->child[0].namb++;
                    par->child[1].namb++;
                }
                else
                {
                    printf("%s", child_name);
                    child->nco++;
                }
                printf("\t%s\t%s\t%d\t%d\t%.4f\t%.4f\n", par_name,role,prev_n,n,prev_len,len);
            }
            if ( n )
                printf("IBD\t%s\t%"PRIhts_pos"\t%"PRIhts_pos"\t%s\t%s\t%s\t%d\t%d\t%.4f\n", chr,site[ileft].pos+1,site[iright].pos+1,
                    child_name,par_name,role, 1 + (((path[ibeg]>>k)&1) ^ orient), n,len);

            prev_iright = iright;
            prev_n   = n;
            prev_len = len;
        }
        #undef LOCALIZES
    }

    par->nsite_tot += nsite;
    par->nsite = 0;
}

static void flush(args_t *args)
{
    int i;
    for (i=0; i<args->nparent; i++) flush_parent(args, &args->parent[i]);
}

bcf1_t *process(bcf1_t *rec)
{
    if ( rec->rid!=args.prev_rid )
    {
        flush(&args);
        args.prev_rid = rec->rid;
        gmap_load(&args, &args.gmap[0], bcf_seqname(args.hdr,rec));
        if ( args.gmap[0].fname && args.gmap[1].fname && !strcmp(args.gmap[0].fname,args.gmap[1].fname) )
        {
            // the same map for both sexes, avoid reading and reporting twice
            gmap_t *src = &args.gmap[0], *dst = &args.gmap[1];
            dst->n = src->n;
            if ( src->n )
            {
                hts_expand(hts_pos_t,src->n,dst->m,dst->pos);
                dst->cm = (double*) realloc(dst->cm, sizeof(double)*dst->m);
                memcpy(dst->pos, src->pos, sizeof(*src->pos)*src->n);
                memcpy(dst->cm, src->cm, sizeof(*src->cm)*src->n);
            }
        }
        else
            gmap_load(&args, &args.gmap[1], bcf_seqname(args.hdr,rec));
    }

    int nsmpl = bcf_hdr_nsamples(args.hdr);
    int ngt = bcf_get_genotypes(args.hdr, rec, &args.gt_arr, &args.mgt_arr);
    if ( ngt<0 ) return NULL;
    ngt /= nsmpl;
    if ( ngt!=2 ) return NULL;      // all samples haploid or polyploid

    int has_ps = 0;
    if ( args.has_ps && !args.ignore_phase && bcf_get_format_int32(args.hdr, rec, "PS", &args.ps_arr, &args.mps_arr)==nsmpl ) has_ps = 1;

    int i,k;
    gt_t parent, other, child;
    for (i=0; i<args.nparent; i++)
    {
        parent_t *par = &args.parent[i];
        parse_genotype(&parent, args.gt_arr + ngt*par->smpl, ngt);
        if ( parent.n!=2 || parent.a[0]==parent.a[1] ) continue;

        uint32_t has = 0, val = 0;
        for (k=0; k<par->nchild; k++)
        {
            child_t *chi = &par->child[k];
            parse_genotype(&child, args.gt_arr + ngt*chi->smpl, ngt);
            if ( !child.n ) continue;
            if ( chi->other>=0 )
            {
                parse_genotype(&other, args.gt_arr + ngt*chi->other, ngt);
                if ( !other.n ) continue;
            }
            else other.n = 0;

            int hap = transmitted_haplotype(&parent,&other,&child);
            if ( hap==3 ) continue;
            if ( hap==0 ) { chi->nmerr++; continue; }
            has |= 1u<<k;
            if ( hap==2 ) val |= 1u<<k;
            chi->ninf++;
        }
        if ( !has ) continue;

        int block = -1;
        if ( parent.phased && !args.ignore_phase )
        {
            block = 0;
            if ( has_ps )
            {
                int32_t ps = args.ps_arr[par->smpl];
                if ( ps!=bcf_int32_missing && ps!=bcf_int32_vector_end && ps>0 ) block = ps;
            }
            for (k=0; k<par->nchild; k++)
                if ( has & (1u<<k) ) par->child[k].nphased++;
        }

        par->nsite++;
        hts_expand(site_t,par->nsite,par->msite,par->site);
        site_t *site = &par->site[par->nsite-1];
        site->pos   = rec->pos;
        site->block = block;
        site->has   = has;
        site->val   = val;
    }
    return NULL;
}

void destroy(void)
{
    flush(&args);

    int i,k;
    for (i=0; i<args.nparent; i++)
    {
        parent_t *par = &args.parent[i];
        const char *par_name = bcf_hdr_int2id(args.hdr,BCF_DT_SAMPLE,par->smpl);
        const char *role = par->is_father ? "father" : "mother";
        for (k=0; k<par->nchild; k++)
        {
            child_t *child = &par->child[k];
            printf("SMPL\t%s\t%s\t%s\t%u\t%u\t%u\t%u\t%u\t%u\n", bcf_hdr_int2id(args.hdr,BCF_DT_SAMPLE,child->smpl),par_name,role,
                child->ninf,child->nphased,child->ndisc,child->nmerr,child->nco,child->namb);
        }
        if ( par->nchild==1 && par->child[0].ninf && !par->child[0].nphased )
            fprintf(stderr,"Warning: crossovers cannot be detected in the only child of %s, the genotypes of the parent are not phased\n", par_name);
    }
    for (i=0; i<args.nparent; i++)
    {
        parent_t *par = &args.parent[i];
        printf("PAR\t%s\t%s\t%d\t%u\t%u\n", bcf_hdr_int2id(args.hdr,BCF_DT_SAMPLE,par->smpl),par->is_father ? "father" : "mother",
            par->nchild,par->nsite_tot,par->nswitch);
        free(par->child);
        free(par->site);
    }
    free(args.parent);
    free(args.smpl2parent);
    free(args.gt_arr);
    free(args.ps_arr);
    free(args.score);
    free(args.src);
    free(args.bptr);
    free(args.path);
    free(args.flip);
    free(args.cm);
    gmap_destroy(&args.gmap[0]);
    gmap_destroy(&args.gmap[1]);
}
