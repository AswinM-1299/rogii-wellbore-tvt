#include <math.h>
#include <stdlib.h>
#include <string.h>
/* 2D grid HMM smoother. state: u = TVT - T0 (grid du, nu cells centered), r = dU/dMD rate (grid dr, nr cells centered at rc)
 steps: nS; dmd[k], dz[k] increment from previous step; E[k*nu] emission (already computed); output post mean of u (smoothed) and filtered mean */
static void shift_fwd(const float*in,float*out,int n,double s){ /* out[j]=in[j-s] linear */
  int k=(int)floor(s); double f=s-k; for(int j=0;j<n;j++){ int a=j-k, b=j-k-1; double v=0; if(a>=0&&a<n) v+=(1-f)*in[a]; if(b>=0&&b<n) v+=f*in[b]; out[j]=(float)v; } }
static void shift_adj(const float*in,float*out,int n,double s){ int k=(int)floor(s); double f=s-k; for(int i=0;i<n;i++){ int a=i+k,b=i+k+1; double v=0; if(a>=0&&a<n) v+=(1-f)*in[a]; if(b>=0&&b<n) v+=f*in[b]; out[i]=(float)v; } }
void gridhmm(int nS,const double*dmd,const double*dz,const double*E,int nu,double du,int nr,double dr,double rc,
   double sig0,double ir,double sir,double vn,double mom,double sigu,double*smean,double*fmean,double*sstd){
  size_t NS=(size_t)nu*nr;
  float*alpha=malloc(sizeof(float)*NS*nS); float*cur=malloc(sizeof(float)*NS),*tmp=malloc(sizeof(float)*NS),*beta=malloc(sizeof(float)*NS);
  float*col=malloc(sizeof(float)*nu),*col2=malloc(sizeof(float)*nu);
  double*ru=malloc(sizeof(double)*nr); for(int j=0;j<nr;j++) ru[j]=rc+(j-(nr-1)/2.0)*dr;
  double*uu=malloc(sizeof(double)*nu); for(int i=0;i<nu;i++) uu[i]=(i-(nu-1)/2.0)*du;
  /* layout: idx = j*nu + i (rate-major) */
  double tot=0; for(int j=0;j<nr;j++) for(int i=0;i<nu;i++){ double p=exp(-0.5*pow(uu[i]/sig0,2)-0.5*pow((ru[j]-ir)/sir,2)); cur[(size_t)j*nu+i]=(float)p; tot+=p; }
  for(size_t q=0;q<NS;q++) cur[q]/=tot;
  int KR=8; double*kr=malloc(sizeof(double)*(2*KR+1));
  for(int k=0;k<nS;k++){
    double D=dmd[k]; if(D<1) D=1;
    double s=vn*sqrt(D)/dr; double ks=0; for(int t=-KR;t<=KR;t++){ kr[t+KR]=exp(-0.5*t*t/(s*s+1e-9)); ks+=kr[t+KR]; } for(int t=0;t<2*KR+1;t++) kr[t]/=ks;
    double m=pow(mom,D);
    /* r diffusion (with mean reversion approx: shift index toward center by (1-m)*r/dr ignored if mom==1) */
    memset(tmp,0,sizeof(float)*NS);
    for(int j=0;j<nr;j++){ double rj=rc+(ru[j]-rc)*m; double jj=(rj-rc)/dr+(nr-1)/2.0; 
      for(int t=-KR;t<=KR;t++){ double tj=jj+t; int a=(int)floor(tj); double f=tj-a; float w1=(float)(kr[t+KR]*(1-f)), w2=(float)(kr[t+KR]*f);
        if(a>=0&&a<nr){ float*o=tmp+(size_t)a*nu; const float*in=cur+(size_t)j*nu; for(int i=0;i<nu;i++) o[i]+=w1*in[i]; }
        if(a+1>=0&&a+1<nr){ float*o=tmp+(size_t)(a+1)*nu; const float*in=cur+(size_t)j*nu; for(int i=0;i<nu;i++) o[i]+=w2*in[i]; } } }
    /* u shift by (r*D - dz)/du */
    tot=0;
    for(int j=0;j<nr;j++){ double sh=(ru[j]*D-dz[k])/du; shift_fwd(tmp+(size_t)j*nu,col,nu,sh);
      if(sigu>0){ double c=sigu*sqrt(D)/du; double w0=1/(1+2*c*c*0.5); double w1=(1-w0)/2; for(int i=0;i<nu;i++){ double v=w0*col[i]+(i>0?w1*col[i-1]:0)+(i<nu-1?w1*col[i+1]:0); col2[i]=(float)v;} memcpy(col,col2,sizeof(float)*nu);} 
      float*o=cur+(size_t)j*nu; for(int i=0;i<nu;i++){ o[i]=(float)(col[i]*E[(size_t)k*nu+i]); tot+=o[i]; } }
    if(tot<=0) tot=1e-30; double fm=0; for(int j=0;j<nr;j++) for(int i=0;i<nu;i++){ cur[(size_t)j*nu+i]/=tot; fm+=cur[(size_t)j*nu+i]*uu[i]; }
    fmean[k]=fm; memcpy(alpha+(size_t)k*NS,cur,sizeof(float)*NS);
  }
  /* backward */
  for(size_t q=0;q<NS;q++) beta[q]=1.0f;
  for(int k=nS-1;k>=0;k--){
    /* posterior at k */
    double pm=0,pt=0,p2=0; float*al=alpha+(size_t)k*NS;
    for(int j=0;j<nr;j++) for(int i=0;i<nu;i++){ double p=al[(size_t)j*nu+i]*beta[(size_t)j*nu+i]; pt+=p; pm+=p*uu[i]; p2+=p*uu[i]*uu[i]; }
    smean[k]=pm/pt; sstd[k]=sqrt(fmax(p2/pt-pow(pm/pt,2),0));
    if(k==0) break;
    double D=dmd[k]; if(D<1) D=1;
    /* D = E_k * beta_k ; un-shift; r-adjoint */
    for(int j=0;j<nr;j++){ float*b=beta+(size_t)j*nu; for(int i=0;i<nu;i++) col[i]=(float)(b[i]*E[(size_t)k*nu+i]);
      double sh=(ru[j]*D-dz[k])/du;
      if(sigu>0){ double c=sigu*sqrt(D)/du; double w0=1/(1+2*c*c*0.5); double w1=(1-w0)/2; for(int i=0;i<nu;i++){ double v=w0*col[i]+(i>0?w1*col[i-1]:0)+(i<nu-1?w1*col[i+1]:0); col2[i]=(float)v;} memcpy(col,col2,sizeof(float)*nu);} 
      shift_adj(col,tmp+(size_t)j*nu,nu,sh); }
    double s=vn*sqrt(D)/dr; double ks=0; for(int t=-KR;t<=KR;t++){ kr[t+KR]=exp(-0.5*t*t/(s*s+1e-9)); ks+=kr[t+KR]; } for(int t=0;t<2*KR+1;t++) kr[t]/=ks;
    double m=pow(mom,D);
    memset(beta,0,sizeof(float)*NS); double bt=0;
    for(int j=0;j<nr;j++){ double rj=rc+(ru[j]-rc)*m; double jj=(rj-rc)/dr+(nr-1)/2.0; float*o=beta+(size_t)j*nu;
      for(int t=-KR;t<=KR;t++){ double tj=jj+t; int a=(int)floor(tj); double f=tj-a; float w1=(float)(kr[t+KR]*(1-f)), w2=(float)(kr[t+KR]*f);
        if(a>=0&&a<nr){ const float*in=tmp+(size_t)a*nu; for(int i=0;i<nu;i++) o[i]+=w1*in[i]; }
        if(a+1>=0&&a+1<nr){ const float*in=tmp+(size_t)(a+1)*nu; for(int i=0;i<nu;i++) o[i]+=w2*in[i]; } }
      for(int i=0;i<nu;i++) bt+=o[i]; }
    if(bt<=0) bt=1e-30; for(size_t q=0;q<NS;q++) beta[q]/=bt/NS;
  }
  free(alpha);free(cur);free(tmp);free(beta);free(col);free(col2);free(ru);free(uu);free(kr);
}
