from numpy import*
def say(s):
 B=array([*b"OZHPI^HhBqDLBgEZCcI]4a5R9><BH546/GNE_dXPJCcXXOrof`b|ndfT`nKprob^f|[LZZ]Pc]JEce"]).reshape(-1,2)/20-3;F=[]
 for x in"-: zh:Z ch:C sh:S ng:N iii:R ii:I ie:iE ei:Ei ian:iEn".split():s=s.replace(*x.split(":"))
 for w in f". {s} .".split():
  if w<"@":F+=[[1,0]*3]*9;continue
  t="1234".find(w[-1]);k="bdgptkjZzqCcfxSsh_lrmn".find(w[0]);w=w[k>=0:-1];d,o=B[t+13];m=18-7*(t<0)
  if~k:l,q=B[k+17];F+=[[.3-k//20*.6,0,q,k//18*.5,l,o]]*[4,3,0,6][k//6]+[[.3,.05,q,0,l,o]]*int("19699900"[k//3])
  for j in range(m):u,v=B["aoeEiuvIRrnN".find(w[j*len(w)//m])];F+=[[u,.012,2,1-.3*j/m,v,o+d*j/m]]
 N=len(F);F=array(F).T;F[3:,1:-1]=(F[3:,:-2]+F[3:,1:-1]+F[3:,2:])/3;a,n,c,g,b,p=[interp(r_[:N-1:.008],r_[:N],x)for x in F];s=.26*2**p;k=c_[1:24];f=k*s;u=f*f;t=.05j*(f+u)-u;v=f/(u+.15)**.9/(a*a+t)/(b*b+t)/(8+t)/(13+t)/(1+(a<0)*2*u);Q=cumsum;y=g/abs(v).sum(0)*(v*exp(1j*k*Q(.4*s)-.2j*u)).real.sum(0)+n*convolve(random.randn(len(a)-6),[1]*7)*cos(Q(.8*c));return y/std(y)/7