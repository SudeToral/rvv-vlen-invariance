#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
static void *w(void *a){ long id=(long)a; unsigned long v; volatile double x=0;
  for(int r=0;r<5;r++){ for(long i=0;i<20000000;i++) x+=i;   /* spin so the scheduler can place/migrate us */
    __asm__ volatile("csrr %0, vlenb":"=r"(v)); printf("thread %ld round %d cpu %d vlen %lu\n",id,r,sched_getcpu(),v*8); fflush(stdout);}
  return 0; }
int main(){ pthread_t t[4]; for(long i=0;i<4;i++) pthread_create(&t[i],0,w,(void*)i); for(int i=0;i<4;i++) pthread_join(t[i],0); return 0; }
