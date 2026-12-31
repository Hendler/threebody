/* Jacobi oscillators of frequency one. Each starting position component
 * has variance 1/2. Spread is the ratio of random momentum to position width. */
function springCloud(t,u,v,spread) {
  "use strict";
  if (![t,u,v,spread].every(Number.isFinite) || spread<=0) {
    throw new RangeError("Expected finite parameters and positive spread");
  }
  const c=Math.cos(t), s=Math.sin(t);
  const scale=2*c*s/(c*c+(u*u+v*v+spread*spread)*s*s);
  const x=u*scale, y=v*scale;
  const r=x/Math.sqrt(1-y*y);
  const a=.5+(Math.asin(r)+r*Math.sqrt(Math.max(0,1-r*r)))/Math.PI;
  return {x,y,a};
}

// Apply the same push to a triangle of Jacobi radius four in the Newtonian solver.
// Each velocity is the gradient of u(a²-b²)/(2√3) + v(a²+b²-2c²)/6.
function pushOrbit(u,v,vertices=null) {
  const x=vertices ? vertices.map(([a,b])=>[4*a,-4*b,0]) :
    [[-2,0,0],[2,0,0],[0,2*Math.sqrt(3),0]];
  const k=[v/3+u/Math.sqrt(3),v/3-u/Math.sqrt(3),-2*v/3];
  const velocity=x.map((p,i)=>p.map((xi,d)=>x.reduce((a,r,j)=>
    i===j?a:a+k[3-i-j]*(xi-r[d]),0)));
  const name=vertices?"Selected shape · gravity":"Your push · gravity";
  return {name,m:[1,1,1],x,v:velocity,duration:.75,fromDisk:!!vertices};
}

if (typeof module!=="undefined") module.exports={springCloud,pushOrbit};
