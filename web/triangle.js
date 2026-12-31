/* Pure three-dimensional Newtonian motion. G=1. The independent arrows are
 * BC and CA. AB closes the loop. Only the camera uses a viewing projection. */
function triangleModel() {
  "use strict";
  const add = (a,b) => [a[0]+b[0],a[1]+b[1],a[2]+b[2]];
  const sub = (a,b) => [a[0]-b[0],a[1]-b[1],a[2]-b[2]];
  const mul = (a,t) => [a[0]*t,a[1]*t,a[2]*t];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross = ([x,y,z],[a,b,c]) => [y*c-z*b,z*a-x*c,x*b-y*a];
  const norm = a => Math.sqrt(dot(a,a));
  const unit = a => mul(a,1/norm(a));
  const sum = ([a,b,c]) => add(a,add(b,c));
  const two = ([a,b,c]) => [sub(c,b),sub(a,c)];
  const close = ([x,y]) => [x,y,mul(add(x,y),-1)];
  const drift = (r,v,h) => r.map((x,i)=>add(x,mul(v[i],h)));
  const total = m => m[0]+m[1]+m[2];
  const center = (m,x) => mul(sum(x.map((v,i)=>mul(v,m[i]))),1/total(m));

  function restore(m,pair) {
    const e=close(pair);
    return m.map((_,i)=>{
      const j=(i+1)%3,k=(i+2)%3;
      return mul(sub(mul(e[j],m[k]),mul(e[k],m[j])),1/total(m));
    });
  }

  function acceleration(m,r) {
    const f=close(r).map(x=>mul(x,1/(dot(x,x)*norm(x))));
    // Cancel the shared term before evaluating very unequal masses.
    return r.map((_,i)=>{
      const j=(i+1)%3,k=(i+2)%3;
      return sub(mul(add(f[j],f[k]),m[i]),mul(f[i],m[j]+m[k]));
    });
  }

  function step(m,r,u,h,accel) {
    const mid=drift(u,accel || acceleration(m,r),h/2);
    const next=drift(r,mid,h), force=acceleration(m,next);
    return [next,drift(mid,force,h/2),force];
  }

  // Only the initial state enters the prediction. Distances are km,
  // velocities km/s and m contains each body's gravitational parameter.
  function january({m,x,v}) {
    const dt=900, weight=1/(2-Math.cbrt(2));
    const pieces=[weight,1-2*weight,weight].map(k=>k*dt);
    let r=two(x), u=two(v), accel, moon=r[0], speed=u[0];
    const frames=[];
    const halfKick=h=>mul(moon,-.5*h*(m[1]+m[2])/norm(moon)**3);
    for (let i=0;i<=30*96;i++) {
      frames.push({three:r[0],two:moon,sun:add(r[0],r[1])});
      if (i===30*96) break;
      // Same fourth-order composition of Verlet for both models.
      for (const h of pieces) {
        [r,u,accel]=step(m,r,u,h,accel);
        speed=add(speed,halfKick(h));
        moon=add(moon,mul(speed,h));
        speed=add(speed,halfKick(h));
      }
    }
    return frames;
  }

  function momentum(m,x,v) {
    return sum(x.map((q,i)=>mul(cross(q,v[i]),m[i])));
  }

  function geometry(m,r,u,v,J) {
    const lengths=close(r).map(norm);
    const diameter=Math.max(...lengths), j=norm(J);
    let n=cross(...r);
    const lineup=norm(n)<=1e-11*diameter**2;
    if (lineup) n=add(cross(u[0],r[1]),cross(r[0],u[1]));
    n=norm(n)>0 ? unit(n) : null;
    const d=n && cross(J,n);
    const result={n,diameter,lineup,lengths,line:null,rate:null,floor:null};
    if (!n || j<=1e-11*total(m)*diameter*Math.max(...v.map(norm)) || norm(d)<=j*1e-9) return result;
    const normalEnergy=m.reduce((s,mass,i)=>s+mass*dot(v[i],n)**2,0);
    result.line=unit(d);
    result.rate=j*normalEnergy/dot(d,d);
    result.floor=4*j/(total(m)*diameter**2);
    return result;
  }

  /* The state holds the center and its velocity as well. Display and CSV
   * choose their own origin. A camera change never restarts the solver. */
  function solve({m,x,v,duration},samples=60,substeps=8) {
    if (![m,x,v].every(a=>a?.length===3) ||
        !m.every(n=>Number.isFinite(n) && n>0) ||
        ![...x,...v].every(r=>r?.length===3 && r.every(Number.isFinite)) ||
        !(duration>0 && duration<=30) ||
        ![samples,substeps].every(n=>Number.isInteger(n) && n>0) ||
        Math.ceil(duration*samples)*substeps>50000) {
      throw Error("Check the three masses, positions, velocities and duration.");
    }
    const count=Math.ceil(duration*samples), dt=duration/(count*substeps);
    const origin=center(m,x), velocity=center(m,v);
    let r=two(x), u=two(v);
    const J=momentum(m,restore(m,r),restore(m,u)), frames=[];
    const axis=norm(J)>0 ? unit(J) : null;
    let scale=0, last=null, angle=0, minimum=0, warning="";
    let accel;
    // Near a close encounter, stop before a fixed step becomes unreliable.
    for (let i=0;i<=count*substeps;i++) {
      const shortest=Math.min(...close(r).map(norm));
      if (!(shortest>0 && dt**2*total(m)<=.0025*shortest**3 &&
            dt*Math.max(...close(u).map(norm))<=.05*shortest)) {
        warning="Stopped before a close encounter. This step size can’t resolve the next pass.";
        if (frames.length<2) throw Error("The bodies start too close for this time step.");
        break;
      }
      const speed=restore(m,u), plane=geometry(m,r,u,speed,J);
      if (!plane.line) angle=minimum=null;
      else if (last && angle!==null) {
        const a=dot(last.line,plane.line);
        const b=dot(axis,cross(last.line,plane.line));
        // A line is unchanged by a half-turn. Lift its angle incrementally.
        const turn=.5*Math.atan2(2*a*b,a*a-b*b);
        if (turn<=0 || Math.max(last.rate,plane.rate)*dt>1) angle=minimum=null;
        else {
          angle+=turn;
          minimum+=dt*(last.floor+plane.floor)/2;
        }
      }
      last=plane;
      if (i%substeps===0) {
        const q=restore(m,r), t=i*dt;
        scale=Math.max(scale,...q.map(norm));
        frames.push({t,q,v:speed,plane,angle,minimum});
      }
      if (i===count*substeps) break;
      // Velocity Verlet, two half kicks around one drift.
      [r,u,accel]=step(m,r,u,dt,accel);
    }
    return {frames,m,J,origin,velocity,scale,dt,warning,end:frames.at(-1).t};
  }

  function absolute(result,frame) {
    const origin=add(result.origin,mul(result.velocity,frame.t));
    return {x:frame.q.map(q=>add(q,origin)),v:frame.v.map(v=>add(v,result.velocity))};
  }
  return {add,sub,mul,dot,cross,norm,unit,solve,absolute,acceleration,restore,geometry,momentum,january};
}

if (typeof module!=="undefined") module.exports=triangleModel;
