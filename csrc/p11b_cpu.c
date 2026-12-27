// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include <stddef.h>
#include <string.h>

// Count sparse entries per row so writers never contend for an append cursor.
int p11b_layout(const uint16_t *w, int rows, int cols, uint8_t *lut,
                int32_t *rp, int32_t *mp) {
    uint64_t hist[256] = {0};
    #pragma omp parallel
    {
        uint64_t local[256] = {0};
        #pragma omp for
        for (size_t i=0; i<(size_t)rows*cols; ++i)
            ++local[(w[i] >> 7) & 255];
        #pragma omp critical
        for (int e=1; e<255; ++e) hist[e] += local[e];
    }
    uint8_t code[256];
    memset(code, 15, sizeof code);
    memset(lut, 0, 16);
    for (int j=0; j<15; ++j) {
        int best=0;
        for (int e=1; e<255; ++e) if (hist[e]>hist[best]) best=e;
        if (!best) break;
        code[best]=j;
        lut[j]=best;
        hist[best]=0;
    }
    #pragma omp parallel for
    for (int r=0; r<rows; ++r) {
        int escapes=0, masks=0;
        const uint16_t *row=w+(size_t)r*cols;
        for (int i=0; i<cols; i+=16) {
            unsigned high=0;
            for (int j=0; j<16; ++j) {
                unsigned b=row[i+j], c=code[(b>>7)&255];
                high |= c;
                escapes += (c==15) & ((b&32767)!=0);
            }
            masks += high>=8;
        }
        rp[r+1]=escapes;
        mp[r+1]=masks;
    }
    rp[0]=mp[0]=0;
    for (int r=0; r<rows; ++r) {
        if (rp[r+1]>INT32_MAX-rp[r] || mp[r+1]>INT32_MAX-mp[r]) return -1;
        rp[r+1]+=rp[r];
        mp[r+1]+=mp[r];
    }
    return 0;
}

void p11b_pack(const uint16_t *w, int rows, int cols, const int32_t *mp,
               uint8_t *sm, uint32_t *words, uint32_t *meta, uint16_t *masks,
               const uint8_t *lut, const int32_t *rp, int32_t *ec, uint32_t *eval) {
    uint8_t code[256];
    memset(code, 15, sizeof code);
    for (int i=0; i<15 && lut[i]; ++i) code[lut[i]]=i;
    size_t tiles=(cols+511u)/512, pairs=(tiles+1)/2;
    #pragma omp parallel for
    for (int r=0; r<rows; ++r) {
        int e=rp[r], m=mp[r];
        uint32_t *base=words+r*pairs*96;
        memset(base, 0, pairs*96*sizeof(*words));
        for (size_t t=0; t<tiles; ++t) {
            uint32_t *info=meta+2*(r*tiles+t);
            uint32_t flags=0;
            info[1]=m;
            for (int l=0; l<32; ++l) {
                size_t col=t*512+l*16;
                if (col>=(size_t)cols) break;
                size_t pos=(size_t)r*cols+col;
                uint64_t low=0;
                unsigned high=0;
                for (int j=0; j<16; ++j) {
                    unsigned b=w[pos+j], c=code[(b>>7)&255];
                    if (c==15) {
                        if (b&32767) { ec[e]=col+j; eval[e++]=b<<16; }
                        b=0;
                    }
                    sm[pos+j]=((b>>8)&128)|(b&127);
                    low |= (uint64_t)(c&7)<<(3*j);
                    high |= (c>>3)<<j;
                }
                if (high) { flags |= 1u<<l; masks[m++]=high; }
                uint32_t *p=base+(t/2)*96+l;
                if (t&1) { p[32]|=low<<16; p[64]=low>>16; }
                else { p[0]=low; p[32]=low>>32; }
            }
            info[0]=flags;
        }
    }
}

void p11b_unpack(const uint8_t *sm, const uint32_t *words, const uint32_t *meta,
                 const uint16_t *masks, const uint8_t *lut, const int32_t *rp,
                 const int32_t *ec, const uint32_t *eval, uint16_t *out, int rows, int cols) {
    size_t tiles=(cols+511u)/512, pairs=(tiles+1)/2;
    #pragma omp parallel for
    for (int r=0; r<rows; ++r) {
        for (size_t t=0; t<tiles; ++t) {
            const uint32_t *info=meta+2*(r*tiles+t);
            unsigned m=info[1];
            for (int l=0; l<32; ++l) {
                size_t col=t*512+l*16;
                if (col>=(size_t)cols) break;
                const uint32_t *p=words+(r*pairs+t/2)*96+l;
                uint64_t low=(t&1) ? (p[32]>>16)|((uint64_t)p[64]<<16)
                                   : p[0]|((uint64_t)p[32]<<32);
                unsigned high=(info[0]>>l)&1 ? masks[m++] : 0;
                size_t pos=(size_t)r*cols+col;
                for (int j=0; j<16; ++j) {
                    unsigned c=((low>>(3*j))&7)|(((high>>j)&1)<<3), b=sm[pos+j];
                    out[pos+j]=((b&128)<<8)|(lut[c]<<7)|(b&127);
                }
            }
        }
        for (int i=rp[r]; i<rp[r+1]; ++i)
            out[(size_t)r*cols+ec[i]]=eval[i]>>16;
    }
}
