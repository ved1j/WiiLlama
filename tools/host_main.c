// Host test harness for the WiiLlama engine: host_test model.bin tok.bin "prompt" [temp] [seed]
#include "../wii/source/llm.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static uint8_t *slurp(const char *p, size_t *n){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(1);}fseek(f,0,SEEK_END);*n=ftell(f);rewind(f);uint8_t*b=malloc(*n);fread(b,1,*n,f);fclose(f);return b;}
static void emit(const char *s, void *u){(void)u;fputs(s,stdout);fflush(stdout);}
int main(int c, char **v){
  size_t nm,nt; uint8_t*mb=slurp(v[1],&nm),*tb=slurp(v[2],&nt);
  Model m; Tokenizer t; Sampler s={0}; const char*e;
  if((e=llm_load(&m,mb,nm,NULL))){puts(e);return 1;}
  if((e=tok_load(&t,tb,nt))){puts(e);return 1;}
  sampler_init(&s,m.c.vocab_size,c>4?atof(v[4]):0.8f,0.9f,c>5?atoll(v[5]):42);
  clock_t t0=clock(); int n=llm_generate(&m,&t,&s,c>3?v[3]:"",0,emit,NULL,NULL);
  printf("\n[%d tok, %.1f tok/s]\n",n,n/((double)(clock()-t0)/CLOCKS_PER_SEC));
}
