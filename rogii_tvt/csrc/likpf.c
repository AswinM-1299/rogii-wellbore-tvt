#include <math.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t s[2];
static inline uint64_t rotl(const uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(void){uint64_t s0=s[0],s1=s[1],r=s0+s1;s1^=s0;s[0]=rotl(s0,55)^s1^(s1<<14);s[1]=rotl(s1,36);return r;}
static inline double unif(void){return (nxt()>>11)*(1.0/9007199254740992.0);}
static int hv=0; static double hs;
static inline double randn(void){ if(hv){hv=0;return hs;} double u,v,q; do{u=2*unif()-1;v=2*unif()-1;q=u*u+v*v;}while(q>=1||q==0); double f=sqrt(-2*log(q)/q); hs=v*f;hv=1;return u*f;}
static inline double interp1(const double*g,int ng,double v,double vmin,double step){
  double x=(v-vmin)/step; int i=(int)floor(x); if(i<0) return g[0]; if(i>=ng-1) return g[ng-1]; double t=x-i; return g[i]*(1-t)+g[i+1]*t;}
/* lik-PF: preds[n_seeds*n], liks[n_seeds] */
void likpf(int n,const double*md,const double*z,const double*gr,const double*gg,int ng,double vmin,double step,
  double gs,double ls,double ir,int N,int n_seeds,int seed_base,double MOM,double VN,double PN,double RP,double RR,double RESAMP,double init_spr,
  double*preds,double*liks){
  double*pos=malloc(N*8),*rate=malloc(N*8),*w=malloc(N*8),*cum=malloc(N*8),*np_=malloc(N*8),*nr=malloc(N*8);
  double tmax=vmin+ng*step;
  for(int sd=0;sd<n_seeds;sd++){
    s[0]=0x9E3779B97F4A7C15ULL*(uint64_t)(seed_base+sd+1); s[1]=0xBF58476D1CE4E5B9ULL^(uint64_t)(seed_base+sd+7); hv=0; for(int k=0;k<20;k++) nxt();
    for(int j=0;j<N;j++){pos[j]=ls+init_spr*randn(); rate[j]=ir+0.01*randn(); w[j]=1.0/N;}
    double ll=0, pm=md[0]-1;
    for(int i=0;i<n;i++){
      double dm=md[i]-pm; if(dm<1) dm=1;
      for(int j=0;j<N;j++){ rate[j]=MOM*rate[j]+VN*randn(); pos[j]+=rate[j]*dm+PN*randn();
        double t=pos[j]-z[i]; if(t<vmin-100) t=vmin-100; if(t>tmax+100) t=tmax+100; pos[j]=t+z[i]; }
      if(!isnan(gr[i])){
        double avg=0,ws=0;
        for(int j=0;j<N;j++){ double d=(gr[i]-interp1(gg,ng,pos[j]-z[i],vmin,step))/gs; double dd=d*d; if(dd>600) dd=600; double lk=exp(-0.5*dd); if(lk<1e-300) lk=1e-300; avg+=w[j]*lk; w[j]*=lk; ws+=w[j]; }
        if(avg<1e-300) avg=1e-300; ll+=log(avg);
        if(ws>0) for(int j=0;j<N;j++) w[j]/=ws; else for(int j=0;j<N;j++) w[j]=1.0/N;
      }
      double ne=0; for(int j=0;j<N;j++) ne+=w[j]*w[j]; ne=1/ne;
      if(ne<RESAMP*N){ double c=0; for(int j=0;j<N;j++){c+=w[j];cum[j]=c;} double u0=unif()/N; int ci=0;
        for(int j=0;j<N;j++){ double u=u0+(double)j/N; while(ci<N-1&&cum[ci]<u) ci++; np_[j]=pos[ci]+RP*randn(); nr[j]=rate[ci]+RR*randn(); }
        for(int j=0;j<N;j++){pos[j]=np_[j];rate[j]=nr[j];w[j]=1.0/N;} }
      double est=0; for(int j=0;j<N;j++) est+=w[j]*(pos[j]-z[i]);
      preds[(size_t)sd*n+i]=est; pm=md[i];
    }
    liks[sd]=ll;
  }
  free(pos);free(rate);free(w);free(cum);free(np_);free(nr);
}
