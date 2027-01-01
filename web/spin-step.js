/* Shifted Numerov step fitted to one nominal turn. Each state holds the two
 * directed edges BC and CA and their velocities in the same order. */
function spinForecast(input, steps, ratio) {
  "use strict";
  if (ratio === undefined) ratio=1;
  const {m,duration,x:x0,v:v0}=input;
  if (!Number.isInteger(steps) || steps<3 || !(duration>0)) throw Error("Invalid grid for one turn.");
  const h=duration/steps, w=ratio*2*Math.PI/duration, t=w*h, c=Math.cos(t);
  const halfCos=Math.cos(t/2), halfSin=Math.sin(t/2);
  const b=h*h*(1/(4*halfSin*halfSin)-1/(t*t));
  const d=(t/Math.sin(t)-1)/(2*t*t);
  const pair=fn=>x0.map((row,i)=>row.map((_,j)=>fn(i,j)));
  function gravity(x) {
    const edges=[...x,x[0].map((u,j)=>-(u+x[1][j]))];
    const f=edges.map(row=>{
      const inv=Math.hypot(...row)**-3;
      return row.map(u=>u*inv);
    });
    return pair((i,j)=>{
      const k=(i+1)%3, l=(i+2)%3;
      return m[i]*(f[k][j]+f[l][j])-(m[k]+m[l])*f[i][j];
    });
  }

  // Start from the observed velocity, correcting the circular prediction at half time.
  const a0=gravity(x0);
  function predict(s) {
    const f=Math.sin(s*t)/w, g=2*(Math.sin(s*t/2)/w)**2;
    return pair((i,j)=>x0[i][j]+f*v0[i][j]+g*a0[i][j]);
  }
  const aHalf=gravity(predict(.5)), full=predict(1);
  let x=pair((i,j)=>full[i][j]+h*h/3*(aHalf[i][j]-halfCos*a0[i][j]+w*halfSin*v0[i][j]));
  let a=gravity(x), prevA=a0, olderA=pair((i,j)=>2*c*a0[i][j]-a[i][j]);
  let prevZ=pair((i,j)=>x0[i][j]-b*a0[i][j]), z=pair((i,j)=>x[i][j]-b*a[i][j]);
  const states=[{x:x0,v:v0}];
  // One extra position supplies the centered velocity at the final time.
  for (let n=1;n<=steps;n++) {
    const nextZ=pair((i,j)=>2*z[i][j]-prevZ[i][j]+h*h*a[i][j]);
    const predictedA=pair((i,j)=>olderA[i][j]+(1+2*c)*(a[i][j]-prevA[i][j]));
    const nextA=gravity(pair((i,j)=>nextZ[i][j]+b*predictedA[i][j]));
    const nextX=pair((i,j)=>nextZ[i][j]+b*nextA[i][j]);
    const prevX=states[n-1].x;
    const v=pair((i,j)=>(nextX[i][j]-prevX[i][j])/(2*h)-h*d*(nextA[i][j]-prevA[i][j]));
    states.push({x,v});
    [prevZ,z]=[z,nextZ];
    [olderA,prevA,a]=[prevA,a,nextA];
    x=nextX;
  }
  return states;
}
if (typeof module!=="undefined") module.exports=spinForecast;
