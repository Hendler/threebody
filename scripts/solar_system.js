"use strict";

// Integrated from initial states only. See docs/planets.md for equations,
// units, physical constants and the scope of the reduced force calculation.
// State 0 is Earth for the lunar test, Jupiter for the Io–Europa test.
// All other vectors point from body 0, which moves too. Units km, s, radians.
function lunarSystem() {
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const times=(a,k)=>[a[0]*k,a[1]*k,a[2]*k];
  const add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
  const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
  const deg=Math.PI/180, c=299792.458, day=86400;
  function axpy(a,x,k) {
    a[0]+=x[0]*k; a[1]+=x[1]*k; a[2]+=x[2]*k;
  }
  function axes(ra,dec,w) {
    const cr=Math.cos(ra), sr=Math.sin(ra), cd=Math.cos(dec), sd=Math.sin(dec);
    const z=[cd*cr,cd*sr,sd];
    if (w===undefined) return {z};
    const n=[-sr,cr,0], b=[-sd*cr,-sd*sr,cd],cw=Math.cos(w),sw=Math.sin(w);
    return {z,x:add(times(n,cw),times(b,sw)),y:sub(times(b,cw),times(n,sw))};
  }
  // NAIF pck00011 IAU lunar angles, days since J2000.
  const argumentsDeg=[[125.045,-1935.5364525],[250.089,-3871.072905],[260.008,475263.3328725],
    [176.625,487269.629985],[357.529,35999.0509575],[311.589,964468.49931],
    [134.963,477198.869325],[276.617,12006.300765],[34.226,63863.5132425],
    [15.134,-5806.6093575],[119.743,131.84064],[239.961,6003.1503825],[25.053,473327.79642]];
  function moonAxes(d) {
    const t=d/36525;
    const a=argumentsDeg.map(([p,v])=>(p+v*t)*deg);
    const s=a.map(Math.sin),co=a.map(Math.cos);
    const ra=269.9949+.0031*t-3.8787*s[0]-.1204*s[1]+.0700*s[2]-.0172*s[3]+.0072*s[5]-.0052*s[9]+.0043*s[12];
    const dec=66.5392+.0130*t+1.5419*co[0]+.0239*co[1]-.0278*co[2]+.0068*co[3]-.0029*co[5]+.0009*co[6]+.0008*co[9]-.0009*co[12];
    const w=38.3213+13.17635815*d-1.4e-12*d*d+3.5610*s[0]+.1208*s[1]-.0642*s[2]+.0158*s[3]+.0252*s[4]-.0066*s[5]-.0047*s[6]-.0046*s[7]+.0028*s[8]+.0052*s[9]+.0040*s[10]+.0019*s[11]-.0044*s[12];
    return axes(ra*deg,dec*deg,w*deg);
  }
  // Slow precession only. No measured pole offsets enter the orbit.
  function earthAxes(d) {
    const t=d/36525;
    return axes(-.641*t*deg,(90-.557*t)*deg);
  }
  // Mean pole from NAIF pck00011. Use Jupiter's two leading even
  // zonal coefficients (Juno) and the same reaction rule as for Earth.
  function jupiterAxes(d) {
    const t=d/36525;
    return axes((268.056595-.006499*t)*deg,(64.495303+.002413*t)*deg);
  }
  function jupiterFigure(r,pole) {
    const radius=71492, j2=.014696572, j4=-.000586609;
    const out=figure(r,pole,radius,j2);
    const rr=dot(r,r), z=dot(r,pole.z), u=z*z/rr;
    // Gradient of -J4 R^4 P4(z/r) / r^5, with P4(s)=(35s^4-30s²+3)/8.
    const k=j4*radius**4/(8*rr**3*Math.sqrt(rr));
    axpy(out,r,k*(315*u*u-210*u+15));
    axpy(out,pole.z,-k*z*(140*u-60));
    return out;
  }
  // Best constant field for relative acceleration error on a ball.
  // Both squared distances are already known from the core pairs.
  function sharedScale(radius2, distance2) {
    if (!(radius2>=0 && radius2<distance2)) throw Error("Solar source must lie outside the ball.");
    return distance2/(distance2+radius2);
  }
  // Extra pull per unit GM from one body's quadrupole. The same
  // vector gives the reaction on the other body after mass weighting.
  function figure(r,pole,radius,j2,c22=0) {
    const rr=dot(r,r), z=dot(pole.z,r), out=times(r,1.5*j2*(5*z*z/rr-1));
    axpy(out,pole.z,-3*j2*z);
    if (c22) {
      const x=dot(pole.x,r), y=dot(pole.y,r);
      axpy(out,pole.x,6*c22*x); axpy(out,pole.y,-6*c22*y);
      axpy(out,r,-15*c22*(x*x-y*y)/rr);
    }
    return times(out,radius*radius/(rr*rr*Math.sqrt(rr)));
  }
  // EIH point masses, Park et al. (2021), eq. 27, beta=gamma=1.
  function relativity(q,v,mu,a,u,limit) {
    const corrected=a.map(p=>p.slice());
    for (let i=0;i<limit;i++) for (let j=0;j<limit;j++) {
      if(i===j) continue;
      const r=sub(q[j],q[i]), rr=dot(r,r), f=mu[j]/(rr*Math.sqrt(rr)*c*c);
      const x=v[i],y=v[j], rv=dot(r,y);
      axpy(corrected[i],r,f*(-4*u[i]-u[j]+dot(x,x)+2*dot(y,y)-4*dot(x,y)-1.5*rv*rv/rr+.5*dot(r,a[j])));
      axpy(corrected[i],sub(x,y),f*(3*rv-4*dot(r,x)));
      axpy(corrected[i],a[j],3.5*f*rr);
    }
    return corrected;
  }
  function rate(state,mu,date,options) {
    // Keep all pairs touching one of the first 'limit' bodies. Each
    // retained pair acts both ways. We can vary the core in the Jupiter test.
    const n=mu.length, limit=options.jupiter ? options.core : options.reduced ? 3 : n;
    const q=state.slice(0,n); q[0]=[0,0,0];
    const w=state.slice(n);
    const a=q.map(()=>[0,0,0]), u=q.map(()=>0);
    let solar=0, distance2=0, radius2=0;
    for(let i=0;i<limit;i++) for(let j=i+1;j<n;j++){
      const r=sub(q[j],q[i]), rr=dot(r,r), h=1/Math.sqrt(rr);
      axpy(a[i],r,mu[j]*h/rr); axpy(a[j],r,-mu[i]*h/rr);
      u[i]+=mu[j]*h; u[j]+=mu[i]*h;
      if (options.share && i===0) {
        if (j===3) { solar=h/rr; distance2=rr; }
        if (j>3) radius2=Math.max(radius2,rr);
      }
    }
    if (options.share) {
      // One common solar acceleration for Ganymede and Callisto.
      // Apply the opposite force to the Sun. This conserves linear
      // momentum, but a shared direction need not conserve angular momentum.
      const f=solar*(options.share==="center" ? 1 : sharedScale(radius2,distance2));
      for (let i=4;i<n;i++) {
        axpy(a[i],q[3],mu[3]*f);
        axpy(a[3],q[3],-mu[i]*f);
      }
    }
    // Eq. 27 uses barycentric velocities. The core's potential and
    // Newtonian acceleration include all selected planets in either mode.
    const acc=options.gr ? relativity(q,w.map((p,i)=>i ? add(p,w[0]) : p),mu,a,u,limit) : a;
    function mutual(i,j,b) {
      axpy(acc[j],b,mu[i]); axpy(acc[i],b,-mu[j]);
    }
    if (options.earth) {
      const pole=earthAxes(date);
      for(let j=1;j<limit;j++) mutual(0,j,figure(q[j],pole,6378.1366,.00108262539));
    }
    if(options.moon) {
      const frame=moonAxes(date);
      for(let j=0;j<limit;j++) if(j!==1)
        mutual(1,j,figure(sub(q[j],q[1]),frame,1738,.000203214360135,.000022380850528171017));
    }
    if (options.jupiter && options.figure) {
      const pole=jupiterAxes(date);
      for(let j=1;j<n;j++) mutual(0,j,jupiterFigure(q[j],pole));
    }
    // The reference body accelerates too. This is the arrow equation.
    for(let i=1;i<n;i++) acc[i]=sub(acc[i],acc[0]);
    return w.concat(acc);
  }
  function run({states,mu,j2000,epochs,steps=192,options={}}) {
    if(states.length!==mu.length || mu.length<3 || !mu.every(m=>m>0 && Number.isFinite(m)) ||
       !Number.isFinite(j2000) || !states.every(p=>p.length===6 && p.every(Number.isFinite)))
      throw Error("Expected at least three finite states and positive GM.");
    if (options.jupiter && (!Number.isInteger(options.core) || options.core<3 ||
        options.core>mu.length || options.earth || options.moon || options.gr || options.reduced))
      throw Error("Invalid Jupiter model or number of core bodies.");
    if (options.share && (!options.jupiter || options.core!==3 || mu.length!==6 ||
        !["center","minimax"].includes(options.share)))
      throw Error("A shared solar field needs the 12-pair Jupiter model.");
    if(!Number.isSafeInteger(steps) || steps<24)
      throw Error("Choose a whole number of at least 24 steps per day.");
    if(!epochs.every((t,i)=>t>=0 && t<=366*day && (!i || t>=epochs[i-1])))
      throw Error("Use ordered samples within one year of the starting epoch.");
    const rel=k=>states.map((p,i)=>i ? sub(p.slice(k,k+3),states[0].slice(k,k+3)) : p.slice(k,k+3));
    let y=rel(0).concat(rel(3)), time=0, index=0;
    const advance=(x,v,h)=>x.map((p,i)=>add(p,times(v[i],h)));
    // Classical RK4 works with the velocity-dependent relativistic term.
    function step(dt) {
      const d=j2000+time/day,half=d+dt/(2*day);
      const k1=rate(y,mu,d,options);
      const k2=rate(advance(y,k1,dt/2),mu,half,options);
      const k3=rate(advance(y,k2,dt/2),mu,half,options);
      const k4=rate(advance(y,k3,dt),mu,d+dt/day,options);
      return y.map((p,i)=>add(p,times(add(add(k1[i],k4[i]),times(add(k2[i],k3[i]),2)),dt/6)));
    }
    return epochs.map(t=>{
      while((index+1)*day/steps<=t) {
        const next=(++index)*day/steps;
        y=step(next-time);
        time=next;
      }
      // An off-grid reading never changes the state used for the next one.
      const x=t>time ? step(t-time) : y;
      const sample=x[1].concat(x[mu.length+1]);
      if (options.jupiter) sample.push(...x[2],...x[mu.length+2]);
      if (!sample.every(Number.isFinite)) throw Error("Non-finite relative state");
      return sample;
    });
  }
  return {run,rate,moonAxes,earthAxes,jupiterAxes,jupiterFigure,sharedScale};
}
module.exports=lunarSystem;
if (require.main===module) {
  const m=lunarSystem();
  const list=JSON.parse(require("fs").readFileSync(0,"utf8"));
  if (process.argv[2]==="--timing") {
    // Warm up once per model. Rotate the execution order between trials.
    const samples=list.map(()=>[]);
    for(const spec of list) m.run(spec);
    for(let trial=0;trial<5;trial++) for(let i=0;i<list.length;i++) {
      const k=(i+trial)%list.length, start=process.hrtime.bigint();
      m.run(list[k]);
      samples[k].push(Number(process.hrtime.bigint()-start)/1e6);
    }
    console.log(JSON.stringify(samples));
  } else {
    console.log(JSON.stringify(list.map(m.run)));
  }
}
