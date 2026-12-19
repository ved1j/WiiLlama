// Host chat harness. env: SYS, TEMP, TOPP, TOPK, MINP, REP, MAXNEW, SEED, FEWSHOT, SOFT,
// CTX (shrink the context window, to exercise forgetting old exchanges)
//   chat_host model.bin tok.bin "msg1" ["msg2" ...]     |   chat_host model.bin tok.bin --tok "text"
// cc -O3 -ffast-math -o chat_host tools/chat_host.c wii/source/llm.c wii/source/skills.c -lm
#include "../wii/source/llm.h"
#include "../wii/source/skills.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint8_t *slurp(const char *p, size_t *n){FILE*f=fopen(p,"rb");fseek(f,0,SEEK_END);*n=ftell(f);rewind(f);uint8_t*b=malloc(*n);fread(b,1,*n,f);fclose(f);return b;}
static void emit(const char *s, void *u){(void)u;fputs(s,stdout);fflush(stdout);}
static float envf(const char*k,float d){const char*v=getenv(k);return v?atof(v):d;}
int main(int argc, char **argv){
  size_t nm,nt; uint8_t*mb=slurp(argv[1],&nm),*tb=slurp(argv[2],&nt);
  static Model m; static Tokenizer t; Sampler s={0}; const char*e;
  if(getenv("CTX")){ int x=atoi(getenv("CTX")); mb[28]=x>>24; mb[29]=x>>16; mb[30]=x>>8; mb[31]=x; }
  if((e=llm_load(&m,mb,nm,NULL))){puts(e);return 1;}
  if((e=tok_load(&t,tb,nt))){puts(e);return 1;}
  if(!strcmp(argv[3],"--tok")){ int tk[512],n; tok_encode(&t,argv[4],0,0,tk,&n); for(int j=0;j<n;j++) printf("%d ",tk[j]); puts(""); return 0; }
  const char*sys=getenv("SYS"); if(!sys) sys="You are a highly knowledgeable assistant. Help the user as much as you can.";
  Chat c; chat_init(&c,&m,&t,sys);
  static const char *ex[] = {
    "Hi! What's your name?", "Hi! I'm Llami, a tiny AI assistant.",
    "What are you running on?", "I run right on a Nintendo Wii, using its little PowerPC processor!",
    "What is the sun made of?", "The sun is a huge ball of hot gas, mostly hydrogen and helium.",
    NULL};
  c.soft_max = (int)envf("SOFT", 0);
  if (getenv("FEWSHOT")) { chat_prime(&c,&m,&t,ex); printf("[primed: %d tokens]\n", c.prefix_len); }
  sampler_init(&s,m.c.vocab_size,envf("TEMP",0.65f),envf("TOPP",0.55f),(uint64_t)envf("SEED",(float)time(NULL)));
  s.topk=(int)envf("TOPK",35); s.rep_penalty=envf("REP",1.176f); s.minp=envf("MINP",0);
  int maxnew=(int)envf("MAXNEW",200);
  for(int i=3;i<argc;i++){
    printf("\n>>> %s\n", argv[i]);
    if(asks_about_self(argv[i])) chat_reset(&c);
    clock_t t0=clock(); int n=chat_send(&c,&m,&t,&s,argv[i],maxnew,emit,NULL,NULL);
    if(c.forgotten) printf("\n[forgot %d exchange(s), %d left]", c.forgotten, c.nturns);
    printf("\n[%d tok, %.0f tok/s, ctx %d/%d]\n",n,n/((double)(clock()-t0)/CLOCKS_PER_SEC),c.pos,m.c.seq_len);
  }
}
