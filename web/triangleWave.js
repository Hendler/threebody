/* A point of the disk represents a triangle up to scale and orientation.
 * The unit square is screen space, with the positive shape axis pointing up. */
function triangleShape() {
  "use strict";
  const root=Math.sqrt(3);
  function point([a,b,c]) {
    const s=(a+b+c)/2;
    if (!(s>0) || !Number.isFinite(s) || Math.max(a,b,c)>s*(1+1e-12) || Math.min(a,b,c)<0) {
      throw new RangeError("Expected triangle lengths");
    }
    const l=a*a+b*b+c*c;
    return [(1+root*(a*a-b*b)/l)/2, 1.5*c*c/l];
  }
  function locate(u,v) {
    let x=2*u-1, y=1-2*v;
    const r=Math.max(1,Math.hypot(x,y));
    x/=r; y/=r;
    // Lengths BC, AC, AB at unit Jacobi radius.
    return [1+(y+root*x)/2,1+(y-root*x)/2,1-y].map(t=>Math.sqrt(Math.max(0,t)));
  }
  function vertices([a,b,c]) {
    if (c<1e-10) return [[0,0],[0,0],[0,-b]];
    const s=(a+b+c)/2;
    const area=Math.sqrt(Math.max(0,s*(s-a)*(s-b)*(s-c)));
    return [[0,0],[c,0],[(c+(b-a)*(b+a)/c)/2,-2*area/c]];
  }
  return {point,locate,vertices};
}

/* The two stored polynomials give the time-independent density and the
 * interference term after integrating over size. See scripts/triangle_wave.py. */
function triangleWave(config) {
  "use strict";
  const {omega,amplitude,rate,horizon,shape:{degree,pairs}}=config;
  function stats(time,phase) {
    if (!(time>=0 && time<=horizon) || ![1,0,-1].includes(phase)) {
      throw new RangeError("Invalid wave time or phase");
    }
    const signal=phase*Math.sin(omega*time);
    const a=.5+amplitude*signal;
    return {signal,a,b:1-a,error:phase===0 ? 0 : rate*time};
  }

  // Build the two layers once. Subsequent frames use only one scalar.
  const xs=new Float64Array(degree+1), ys=xs.slice(), zs=xs.slice();
  xs[0]=ys[0]=zs[0]=1;
  function components(a,b,c) {
    const s=(a+b+c)/2;
    const x=1-a/s, y=1-b/s, z=1-c/s;
    for (let i=1;i<=degree;i++) {
      xs[i]=xs[i-1]*x; ys[i]=ys[i-1]*y; zs[i]=zs[i-1]*z;
    }
    let p=0, base=0, interference=0;
    for(let i=0;i<=degree;i++) for(let j=0;j<=degree-i;j++) {
      const term=xs[i]*ys[j]*zs[degree-i-j];
      base+=pairs[p][0]*term;
      interference+=pairs[p][1]*term;
      p++;
    }
    // Unit-disk area measure. R^5 dR = s^5 ds / (s/R)^6.
    const jac=3*Math.sqrt(3)/(16*s**6);
    return [base*jac, interference*jac];
  }

  return {stats,...triangleShape(),components,horizon,omega,peak:Math.PI/(2*omega)};
}

if (typeof module!=="undefined") module.exports=triangleWave;
