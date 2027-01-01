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
        if (frames.length<2) throw new RangeError("The bodies start too close for this time step.");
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

  // Three equally spaced position samples only. The moving camera is irrelevant.
  // Compare the information in the sides to the full inertial paths.
  function weigh([left,middle,right]) {
    if (!right) throw Error("This run stopped before it could record three frames.");
    const h=middle.t-left.t;
    if (!(h>0 && Math.abs(right.t-middle.t-h)<1e-9*h)) throw Error("Use equally spaced frames.");
    const acc=middle.x.map((p,i)=>mul(add(sub(left.x[i],p),sub(right.x[i],p)),1/(h*h)));
    const f=close(two(middle.x)).map(x=>mul(x,1/norm(x)**3));
    const a=close(two(acc)), s=sum(f), ss=dot(s,s);
    const product=(x,y)=>total(x.map((v,i)=>dot(v,y[i])));
    const energy=product(f,f);
    const positive=m=>m.every(x=>Number.isFinite(x) && x>0) ? m : null;

    // Crossing each body's acceleration with one of its pull directions
    // removes the corresponding unknown. The other coefficient is a mass.
    const paths=positive(f.map((v,i)=>{
      const j=(i+1)%3,k=(i+2)%3;
      const u=cross(f[k],v), w=cross(v,f[j]), den=dot(u,u)+dot(w,w);
      return den<=1e-18*energy*energy ? NaN :
        (dot(u,cross(v,acc[j]))+dot(w,cross(v,acc[k])))/den;
    }));
    if (ss<=1e-18*energy) {
      return {paths,sides:null,equilateral:true,mass:-product(f,a)/energy};
    }
    const beta=f.map(x=>dot(x,s)/ss);
    const p=f.map((x,i)=>sub(x,mul(s,beta[i]))), size=product(p,p);
    if (size<=1e-18*energy) return {paths,sides:null,collinear:true};
    const mass=-product(p,a)/size;
    const sides=positive(a.map((x,i)=>beta[i]*mass+dot(x,s)/ss));
    return {paths,sides,mass};
  }

  // Like scripts/weigh_triangle.py, take one Verlet step per saved frame.
  // Only the first three timed positions enter this prediction.
  function predictThree(samples,count) {
    if (samples.length!==3 || !Number.isInteger(count) || count<0 || count>50000)
      throw Error("Use three observations and a valid forecast length.");
    const fit=weigh(samples), m=fit.sides;
    if (!m || !count) return {fit};
    const [left,middle,right]=samples, h=middle.t-left.t;
    const v=right.x.map((x,i)=>mul(sub(x,left.x[i]),.5/h));
    const origin=center(m,middle.x), velocity=center(m,v);
    let r=two(middle.x), u=two(v), accel;
    const predictions=[];
    for (let i=1;i<=count+1;i++) {
      const shortest=Math.min(...close(r).map(norm));
      // The forecast uses a coarser step than the simulation. Don't report
      // a maximum across an encounter with an unresolved close pass.
      if (!(shortest>0 && h*h*total(m)<=.01*shortest**3 &&
          h*Math.max(...close(u).map(norm))<=.1*shortest)) return {fit,unresolved:true};
      [r,u,accel]=step(m,r,u,h,accel);
      if (i===1) continue; // Third input frame, excluded from scoring.
      const at=add(origin,mul(velocity,h*i));
      predictions.push(restore(m,r).map(p=>add(p,at)));
    }
    return {fit,predictions};
  }
  function scoreThree(predictions,observed) {
    if (!predictions.length || predictions.length!==observed.length) throw Error("Check forecast length.");
    const lengths=x=>close(two(x)).map(norm);
    let position=0,length=0;
    predictions.forEach((x,i)=>{
      const truth=observed[i], d=lengths(truth);
      position=Math.max(position,...x.map((p,k)=>norm(sub(p,truth[k]))));
      length=Math.max(length,...lengths(x).map((v,k)=>Math.abs(v-d[k])));
    });
    return {position,length};
  }
  return {add,sub,mul,dot,cross,norm,unit,solve,absolute,acceleration,restore,geometry,momentum,
    january,weigh,predictThree,scoreThree};
}

if (typeof module!=="undefined") module.exports=triangleModel;
