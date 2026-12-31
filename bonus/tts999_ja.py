from numpy import*
def say(s):
 B=array([*b"KAbdWPKFbb[Pnj]znjevlha|NP[NZZ`ZKFbdNWAnCXFgFO6Z"]).reshape(-1,2)/20-3;F=[];p=z=0
 for x in"sh:S ch:C ts:Z n':N ou:oo sS:SS".split():s=s.replace(*x.split(":"))
 for w in f". {s} .".split():
  if w<"@":F+=[[1,0,0,2,2,0]]*9;p=0;continue
  j=0
  for x,y in zip(w,w[1:]+" "):
   if x=="n"and y not in"aiueoy":x="N"
   k="bdgptkjZCzSsfh_rmnaiueoNyw".find(x)
   if 0<=k<18:l,q=B[k];F+=[[.3-k//16*.6,k//15*.7,0,q,l,z]]*(int("443005"[k//3])-3*(k==15))+[[.3,0,.18,q,l,z]]*int("156870"[k//3])*(x!=y or k>8)
   elif k>17:u,v=B[k-5*(k>23)];z=j-.01*p;j=.15;p+=k<24;F+=[[u,1,.03,2,v,z]]*(11-9*(k>23))
 N=len(F);F=array(F).T;F[4:,1:-1]=(F[4:,:-2]+F[4:,1:-1]+F[4:,2:])/3;a,g,n,c,b,p=[interp(r_[:N-1:1/128],r_[:N],x)for x in F];s=.26*2**p;k=c_[1:24];f=k*s;u=f*f;t=.14j*f-u;v=f/(u+.08)**.8/(a*a+t)/(b*b+t)/(9+t)/(13+t)/(1+(a<0)*2*u);Q=cumsum;y=g/abs(v).sum(0)*sum(v*exp(1j*k*Q(.4*s)),0).real+n*convolve(random.randn(len(a)-6),[1]*7)*cos(Q(.8*c));return y/std(y)/7