import{mkdirSync as M,readdirSync as D,readFileSync as F,writeFileSync as S}from'node:fs';
import{join as J}from'node:path';
const N=-1e18,E=Math.exp,G=Math.log1p;
const LT=new Float64Array(4001);for(let i=0;i<=4000;i++)LT[i]=G(E(-20+i*.005));
const lse=(a,b)=>{if(a<b)[a,b]=[b,a];const d=b-a;return d<-20?a:a+LT[((d+20)*200+.5)|0]};
let curDl=0;
function solve(w,h,rows,cols,dl,variant=0){curDl=dl;const tStart=Date.now();
const L=[];
for(let r=0;r<h;r++)L.push([rows[r],Int32Array.from({length:w},(_,c)=>r*w+c),Int32Array.from({length:w},(_,c)=>h+c)]);
for(let c=0;c<w;c++)L.push([cols[c],Int32Array.from({length:h},(_,r)=>r*w+c),Int32Array.from({length:h},(_,r)=>r)]);
const n1=Math.max(w,h),m1=Math.max(1,...rows.map(a=>a.length),...cols.map(a=>a.length));
const can=new Uint8Array((n1+1)*(m1+1)),pre2=new Uint8Array((n1+1)*(m1+1));
const cF=new Uint8Array(n1),cE=new Uint8Array(n1),eP=new Int32Array(n1+1);
function line(l,g,ch){
const[cl,ix,cr]=l,n=ix.length,m=cl.length,T=m+1;
for(let i=0;i<n;i++)eP[i+1]=eP[i]+(g[ix[i]]===2?1:0);
const fit=(i,k)=>i+cl[k]<=n&&eP[i+cl[k]]-eP[i]===0&&(i+cl[k]===n||g[ix[i+cl[k]]]!==1);
can.fill(0,0,(n+1)*T);can[n*T+m]=1;
for(let i=n-1;i>=0;i--)for(let k=m;k>=0;k--){
let v=g[ix[i]]!==1&&can[(i+1)*T+k]?1:0;
if(!v&&k<m&&fit(i,k)){const e=i+cl[k];if(can[(e<n?e+1:n)*T+k+1])v=1}
can[i*T+k]=v}
if(!can[0])return 0;
pre2.fill(0,0,(n+1)*T);pre2[0]=1;
for(let i=0;i<=n;i++)for(let k=0;k<=m;k++){
if(!pre2[i*T+k])continue;
if(i<n&&g[ix[i]]!==1)pre2[(i+1)*T+k]=1;
if(k<m&&i<n&&fit(i,k)){const e=i+cl[k];pre2[(e<n?e+1:n)*T+k+1]=1}}
cF.fill(0,0,n);cE.fill(0,0,n);
for(let i=0;i<n;i++)for(let k=0;k<=m;k++){
if(!pre2[i*T+k])continue;
if(g[ix[i]]!==1&&can[(i+1)*T+k])cE[i]=1;
if(k<m&&fit(i,k)){const e=i+cl[k];
if(can[(e<n?e+1:n)*T+k+1]){for(let j=i;j<e;j++)cF[j]=1;if(e<n)cE[e]=1}}}
for(let i=0;i<n;i++){
if(!cF[i]&&!cE[i])return 0;
if(cF[i]!==cE[i]){const v=cF[i]?1:2,cur=g[ix[i]];
if(!cur){g[ix[i]]=v;ch.push(cr[i])}else if(cur!==v)return 0}}
return 1}
function prop(g,q){
const inq=new Uint8Array(L.length),qq=[...q];
for(const x of qq)inq[x]=1;
let pc=0;
while(qq.length){if(!(++pc&31)&&Date.now()>curDl)return 0;const id=qq.pop();inq[id]=0;const ch=[];
if(!line(L[id],g,ch))return 0;
for(const c of ch)if(!inq[c]){inq[c]=1;qq.push(c)}}
return 1}
const all=L.map((_,i)=>i);
const tot=rows.flat().reduce((a,b)=>a+b,0),pri=Math.log(tot/(w*h-tot));
const R=new Float64Array(w*h),C=new Float64Array(w*h),bias=new Float64Array(w*h);
const lpf=new Float64Array(n1),lpe=new Float64Array(n1),pre=new Float64Array(n1+1);
const al=new Float64Array((n1+1)*(m1+1)),be=new Float64Array((n1+1)*(m1+1));
const lPf=new Float64Array(n1),lPe=new Float64Array(n1),hh=new Float64Array(n1),out=new Float64Array(n1);
let clamp=10,damp=.5;
function lbp(cl,n){
const m=cl.length,T=m+1;
for(let i=0;i<n;i++){const x=hh[i];lpf[i]=-G(E(-x));lpe[i]=-G(E(x));pre[i+1]=pre[i]+lpf[i]}
al.fill(N,0,(n+1)*T);be.fill(N,0,(n+1)*T);al[0]=0;
for(let i=0;i<=n;i++)for(let k=0;k<=m;k++){const a=al[i*T+k];if(a===N)continue;
if(i<n){const j=(i+1)*T+k;al[j]=lse(al[j],a+lpe[i])}
if(k<m&&i+cl[k]<=n){const e=i+cl[k],j=(e<n?e+1:n)*T+k+1;
al[j]=lse(al[j],a+pre[e]-pre[i]+(e<n?lpe[e]:0))}}
be[n*T+m]=0;
for(let i=n;i>=0;i--)for(let k=m;k>=0;k--){
if(i===n&&k===m)continue;let v=N;
if(i<n&&be[(i+1)*T+k]!==N)v=lse(v,lpe[i]+be[(i+1)*T+k]);
if(k<m&&i+cl[k]<=n){const e=i+cl[k];
if(be[(e<n?e+1:n)*T+k+1]!==N)v=lse(v,pre[e]-pre[i]+(e<n?lpe[e]:0)+be[(e<n?e+1:n)*T+k+1])}
be[i*T+k]=v}
lPf.fill(N,0,n);lPe.fill(N,0,n);
for(let i=0;i<n;i++)for(let k=0;k<=m;k++){const a=al[i*T+k];if(a===N)continue;
if(be[(i+1)*T+k]!==N)lPe[i]=lse(lPe[i],a+lpe[i]+be[(i+1)*T+k]);
if(k<m&&i+cl[k]<=n){const e=i+cl[k];
if(be[(e<n?e+1:n)*T+k+1]!==N){
const t=a+pre[e]-pre[i]+(e<n?lpe[e]:0)+be[(e<n?e+1:n)*T+k+1];
for(let j=i;j<e;j++)lPf[j]=lse(lPf[j],t);
if(e<n)lPe[e]=lse(lPe[e],t)}}}
for(let i=0;i<n;i++)out[i]=lPf[i]-lPe[i]-hh[i]}
function bp(g,it,rf=0){
for(let t=0;t<it;t++){
if(Date.now()>curDl)break;
for(let r=0;r<h;r++){
for(let c=0;c<w;c++){const i=r*w+c;hh[c]=g[i]===1?40:g[i]===2?-40:pri+bias[i]+C[i]}
lbp(rows[r],w);
for(let c=0;c<w;c++){const i=r*w+c;R[i]=damp*R[i]+(1-damp)*Math.max(-clamp,Math.min(clamp,out[c]))}}
for(let c=0;c<w;c++){
for(let r=0;r<h;r++){const i=r*w+c;hh[r]=g[i]===1?40:g[i]===2?-40:pri+bias[i]+R[i]}
lbp(cols[c],h);
for(let r=0;r<h;r++){const i=r*w+c;C[i]=damp*C[i]+(1-damp)*Math.max(-clamp,Math.min(clamp,out[r]))}}
if(rf)for(let i=0;i<w*h;i++)bias[i]+=rf*Math.tanh((pri+bias[i]+R[i]+C[i])/4)}
const b=new Float64Array(w*h);
for(let i=0;i<w*h;i++)b[i]=pri+bias[i]+R[i]+C[i];
return b}
let nodes=0,cap=0;
function dfs(g,q,ord,bel){
if(++nodes>cap)return null;
if(Date.now()>curDl)return null;
if(!prop(g,q))return null;
let best=-1;
for(const i of ord)if(!g[i]){best=i;break}
if(best<0)return g;
const r=(best/w)|0,c=best%w,first=bel[best]>0?1:2;
for(const v of[first,3-first]){
const g2=Int8Array.from(g);g2[best]=v;
const res=dfs(g2,[r,h+c],ord,bel);
if(res)return res;
if(nodes>cap)return null}
return null}
const g0=new Int8Array(w*h);
if(!prop(g0,all))return g0;
if(g0.every(v=>v))return g0;
let last=null;
function tryFix(bel,th,conf,cp){
const g=Int8Array.from(g0);
for(let i=0;i<w*h;i++)if(!g[i]&&Math.abs(bel[i])>=th)g[i]=bel[i]>0?1:2;
if(!prop(g,all))return null;
if(g.every(v=>v))return g;
const ord=[...Array(w*h).keys()].sort((a,b)=>conf?Math.abs(bel[b])-Math.abs(bel[a]):Math.abs(bel[a])-Math.abs(bel[b]));
nodes=0;cap=cp;
return dfs(g,all,ord,bel)}
function signCheck(bel){
const sg=new Int8Array(w*h);for(let i=0;i<w*h;i++)sg[i]=bel[i]>0?1:2;
const gg=Int8Array.from(sg);const keep=curDl;curDl=dl;
const ok=prop(gg,all)&&gg.every(v=>v);curDl=keep;
return ok?sg:null}
const attempts=variant?[[100,.25,12,.03,3.5,.4,0],[60,.4,8,0,2,.65,1],[150,.2,20,.01,4,.85,0],[50,.3,14,.08,3,1,0]]
:[[60,.3,14,0,3,.25,0],[80,.3,14,.05,3,.45,0],[40,.5,10,0,2.5,.62,1],[120,.2,20,.02,4,.8,0]];
for(const[it,dp,cl,rf,th,fr,conf]of attempts){
if(Date.now()>dl)break;
curDl=Math.min(dl,tStart+fr*(dl-tStart));
R.fill(0);C.fill(0);bias.fill(0);damp=dp;clamp=cl;
const bel=bp(g0,it,rf);last=bel;
const sg=signCheck(bel);if(sg)return sg;
const res=tryFix(bel,th,conf,1e9);
if(res)return res}
// original cumulative ladder
if(Date.now()<dl){
curDl=dl;R.fill(0);C.fill(0);bias.fill(0);clamp=10;damp=.5;
const ladder=[[40,2.5,1500],[10,4,1500],[10,6,3000],[0,1e9,60000],[60,3,3000,1],[10,5,3000],[0,1e9,200000]];
for(const[it,th,cp,reset]of ladder){
if(Date.now()>dl)break;
if(reset){R.fill(0);C.fill(0);bias.fill(0);clamp=14;damp=.3}
const bel=bp(g0,it);last=bel;
const sg=signCheck(bel);if(sg)return sg;
const res=tryFix(bel,th,1,cp);
if(res)return res}}
curDl=dl;
const g=Int8Array.from(g0);
for(let i=0;i<w*h;i++)if(!g[i])g[i]=last&&last[i]>0?1:2;
return g}
const I=process.env.MAKEFUN_INPUT_DIR??'/input',O=process.env.MAKEFUN_OUTPUT_DIR??'/output';
const start=Date.now(),ids=D(I).sort();
const puz=ids.map(id=>{
const ls=F(J(I,id,'puzzle.txt'),'utf8').trim().split('\n');
const[w,h]=ls[0].trim().split(/\s+/).map(Number);
const clue=s=>{const a=s.trim().split(/\s+/).map(Number);return a.length===1&&a[0]===0?[]:a};
return{id,w,h,rows:ls.slice(1,1+h).map(clue),cols:ls.slice(1+h,1+h+w).map(clue),g:null}});
puz.sort((a,b)=>b.w*b.h-a.w*a.h);
function valid(p,g){
for(let r=0;r<p.h;r++){let run=0;const out=[];
for(let c=0;c<p.w;c++){if(g[r*p.w+c]===1)run++;else if(run){out.push(run);run=0}}
if(run)out.push(run);if(out.join()!==p.rows[r].join())return 0}
for(let c=0;c<p.w;c++){let run=0;const out=[];
for(let r=0;r<p.h;r++){if(g[r*p.w+c]===1)run++;else if(run){out.push(run);run=0}}
if(run)out.push(run);if(out.join()!==p.cols[c].join())return 0}
return 1}
for(let pass=0;pass<2;pass++){
const todo=puz.filter(p=>!p.g||!valid(p,p.g));
if(!todo.length)break;
let remArea=todo.reduce((a,p)=>a+p.w*p.h,0);
for(const p of todo){
const now=Date.now();if(now>start+49500)break;
const budget=Math.max(300,(start+(pass?50000:42000)-now)*p.w*p.h/remArea);
remArea-=p.w*p.h;
const g=solve(p.w,p.h,p.rows,p.cols,Math.min(start+50500,now+budget),pass);
if(!p.g||valid(p,g))p.g=g}}
for(const p of puz){
const or=[];
for(let r=0;r<p.h;r++){let s='';for(let c=0;c<p.w;c++)s+=p.g&&p.g[r*p.w+c]===1?'#':'.';or.push(s)}
M(J(O,p.id),{recursive:true});
S(J(O,p.id,'solution.txt'),or.join('\n')+'\n')}
