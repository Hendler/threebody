/* Three equal point masses in the x,z plane. G = 1.
 * The script building index.html supplies the same masses, initial state,
 * fields and jerk bound as the independent 3D Python experiment.
 */
function createPhysics(config) {
  "use strict";
  const {bodies, wind, shear, offset, gradient} = config.medium;
  const n = 6; // coordinates, followed by the six velocity components

  function initial(spin, kick) {
    const y = new Float64Array(2 * n);
    bodies.forEach(({pos, vel}, i) => {
      y[2*i] = pos[0];
      y[2*i+1] = pos[2];
      y[n+2*i] = spin*vel[0];
      y[n+2*i+1] = spin*vel[2];
    });
    // Δv_B = k*(B-A). No impulses on either of the other bodies.
    y[n+2] += kick*(y[2]-y[0]);
    y[n+3] += kick*(y[3]-y[1]);
    return y;
  }

  function derivative(y, air, out, thrust) {
    for (let i = 0; i < n; i += 2) {
      const b = bodies[i/2];
      const x = y[i], z = y[i+1], vx = y[i+n], vz = y[i+n+1];
      out[i] = vx;
      out[i+1] = vz;
      out[i+n] = air ? b.drag*(wind[0]+shear*z-vx) : 0;
      out[i+n+1] = air
        ? b.drag*(wind[2]-vz) + b.lift*(offset+gradient[0]*x+gradient[2]*z) : 0;
    }
    for (let i = 0; i < n; i += 2) {
      for (let j = i+2; j < n; j += 2) {
        const dx = y[j]-y[i], dz = y[j+1]-y[i+1];
        const r2 = dx*dx + dz*dz;
        if (!(r2 > 1e-10)) throw new Error("Bodies too close to integrate safely.");
        const factor = 1/(r2*Math.sqrt(r2));
        const ax = dx*factor, az = dz*factor;
        out[i+n] += bodies[j/2].mass*ax;
        out[i+n+1] += bodies[j/2].mass*az;
        out[j+n] -= bodies[i/2].mass*ax;
        out[j+n+1] -= bodies[i/2].mass*az;
      }
    }
    // A finite push tracks the *current* AB vector throughout the pulse.
    out[n+2] += thrust*(y[2]-y[0]);
    out[n+3] += thrust*(y[3]-y[1]);
  }

  // RK4 buffers are reused. The bounded simulation ends before rendering starts.
  const [a,b,c,d,tmp] = Array.from({length:5}, () => new Float64Array(2*n));
  function advance(y, dt, air, thrust = 0, finalThrust = thrust) {
    const middle = (thrust+finalThrust)/2;
    derivative(y,air,a,thrust);
    for (let i=0; i<2*n; ++i) tmp[i] = y[i]+dt*a[i]/2;
    derivative(tmp,air,b,middle);
    for (let i=0; i<2*n; ++i) tmp[i] = y[i]+dt*b[i]/2;
    derivative(tmp,air,c,middle);
    for (let i=0; i<2*n; ++i) tmp[i] = y[i]+dt*c[i];
    derivative(tmp,air,d,finalThrust);
    for (let i=0; i<2*n; ++i) y[i] += dt/6*(a[i]+2*b[i]+2*c[i]+d[i]);
  }

  // atan2 of the unsigned cross product and dot product gives ∠BAC.
  function angle(y) {
    const x = y[2]-y[0], z = y[3]-y[1], p = y[4]-y[0], q = y[5]-y[1];
    return Math.atan2(Math.abs(x*q-z*p), x*p+z*q);
  }

  // Integrate outwards from the start of the push. Never smear a velocity
  // jump across a step. Sample the much shorter inference window separately.
  function stateAt(time, spin, kick, air, duration = 0, profile = "box", steps = 16) {
    const y = initial(spin, duration || time < 0 ? 0 : kick);
    const elapsed = time+duration/2;
    const active = Math.min(duration,Math.max(0,elapsed));
    if (active > 0 && profile === "tent") {
      const thrust = t => 2*kick/duration*Math.max(0,1-Math.abs(2*t/duration-1));
      // Split at the apex so the fractional acceleration is linear on each step.
      for (const start of [0,duration/2]) {
        const dt = Math.min(active-start,duration/2)/steps;
        if (dt<=0) break;
        for (let i=0; i<steps; ++i) {
          advance(y,dt,air,thrust(start+i*dt),thrust(start+(i+1)*dt));
        }
      }
    } else if (active > 0) {
      for (let i=0; i<steps; ++i) advance(y,active/steps,air,kick/duration);
    }
    const free = elapsed-active;
    if (free !== 0) {
      for (let i=0; i<steps; ++i) advance(y,free/steps,air);
    }
    return y;
  }

  function path(spin, kick, air, start, end, duration = 0, profile = "box", hz = 240) {
    const zero = Math.round(-start*hz), last = zero + Math.round(end*hz);
    const samples = new Array(last+1);
    for (const dir of [-1,1]) {
      let y = initial(spin, dir < 0 ? 0 : kick);
      for (let i=zero; i>=0 && i<=last; i+=dir) {
        // Integrate to each frame boundary in the short central segment.
        if (duration && Math.abs(i-zero) <= Math.ceil(duration*hz/2)) {
          y = stateAt((i-zero)/hz,spin,kick,air,duration,profile);
        }
        samples[i] = y.slice();
        if (i+dir >= 0 && i+dir <= last) advance(y, dir/hz, air);
      }
    }
    function at(time) {
      const index = Math.max(0,Math.min(last,zero+time*hz));
      const lo = Math.floor(index);
      if (index === lo) return samples[lo];
      const p = samples[lo], q = samples[lo+1];
      const result = new Float64Array(n);
      for (let i=0; i<n; ++i) result[i] = p[i]+(q[i]-p[i])*(index-lo);
      return result;
    }
    return {at, samples, hz, zero};
  }

  // A triangular profile has L(t) quartic before division by t. Find
  // the two contacts and match the initial slopes, as in angle_recovery.py.
  function tentPoints(d) {
    function gap(s) {
      const pivot=s>=d ? s : d*(2-d/s);
      function height(t) {
        const moment=t<d ? t**3/d*(2/3-t/d/4) : t*t/2-d*d/12;
        return t**3-3*s*moment;
      }
      if (height(pivot)>-1) return {gap:-Infinity};
      function root(lo,hi,sign) {
        for(let i=0; i<55; ++i) {
          const x=(lo+hi)/2;
          if(sign*height(x)<1) lo=x;
          else hi=x;
        }
        return (lo+hi)/2;
      }
      function slope(t) {
        const zPrime=t<d ? t*t/d*(1-t/(3*d)) : t-d/3;
        return 3*s*zPrime-1.5*t*t;
      }
      const a=root(0,pivot,-1), b=root(pivot,2*s+2,1);
      return {gap:slope(b)-slope(a),a,b,s};
    }
    let lo=d/2, hi=d+3;
    for (let i=0; i<55; ++i) {
      const s=(lo+hi)/2;
      if (gap(s).gap<0) lo=s;
      else hi=s;
    }
    return gap(hi);
  }

  // Optimal offsets in units of h. Short pushes use only the variance.
  function turningPoints(d,profile="box") {
    if (profile==="tent" && d>2*(Math.sqrt(2)-1)) return tentPoints(d);
    if (d <= 1) {
      const s = Math.sqrt(3+d*d/(profile==="tent" ? 2 : 1));
      return {a:s-1, b:s+1, s};
    }
    let lo=1, hi=2, p, extra, w;
    for(let i=0; i<54; ++i) {
      p=(lo+hi)/2;
      extra=p**3/d/d;
      w=extra+Math.sqrt(extra**2+p*(p*p-1)/d);
      if (p*(p*p-3)/2+w*w*(w-1.5*extra) < 1) lo=p;
      else hi=p;
    }
    return {a:d/p, b:d+w, s:d+extra};
  }

  function response(t,delta,profile) {
    if (profile==="tent") {
      return t < delta ? t*t/(6*delta)*(4-t/delta) : t-2*delta/3+delta*delta/(6*t);
    }
    return t < delta ? t*t/(3*delta) : t-delta+delta*delta/(3*t);
  }

  function schedule(kick, epsilon, rate, duration=0, profile="box") {
    if (kick === 0) return null;
    const M = duration ? config.finiteJerk : config.jerk;
    const h = Math.cbrt(3*epsilon/M);
    const delta = duration/2;
    const {a,b,s}=turningPoints(delta/h,profile);
    let near = a*h, far = b*h, error = s*M*h/Math.abs(kick);
    if (rate) {
      const count = Math.floor(rate*config.window);
      error = Infinity;
      for (let j=2; j<=count; ++j) {
        const y = j/rate;
        for (let i=1; i<j; ++i) {
          const x = i/rate;
          const gain = response(y,delta,profile)-response(x,delta,profile);
          const bound = (M*(y*y-x*x)/3+2*epsilon*(1/x+1/y))/(Math.abs(kick)*gain);
          if (bound < error) {
            near = x;
            far = y;
            error = bound;
          }
        }
      }
    }
    if (!(near > 0 && near < far && far <= config.window && Number.isFinite(error))) {
      throw new Error("These sample times fall outside the validated window.");
    }
    const variance = duration**2/(profile==="tent" ? 24 : 12);
    return {near, far, times:[-far,-near,near,far], kick, error, epsilon, duration, profile, variance, h, M};
  }

  function estimate(plan, readings) {
    const [f0,f1,f2,f3] = readings;
    const outer = (f3-f0)/(2*plan.far), inner = (f2-f1)/(2*plan.near);
    const gain = plan.near >= plan.duration/2
      ? (plan.far-plan.near)*(1-plan.variance/(plan.near*plan.far))
      : response(plan.far,plan.duration/2,plan.profile) - response(plan.near,plan.duration/2,plan.profile);
    return 2*(outer-inner)/(plan.kick*gain);
  }

  function measure(plan, spin, air) {
    const readings = plan.times.map(t => angle(stateAt(t,spin,plan.kick,air,plan.duration,plan.profile)));
    const value = estimate(plan, readings);
    return {readings, value, decided: Math.abs(value)>plan.error};
  }

  // Exact solution of the feedback-controlled example in perfect_spin.py.
  // The orbit is a unit circle until the outward push begins. Continue
  // the radial motion at constant speed after the acceleration switches off.
  function controlled(spin, start, end) {
    const {kick, duration, speed} = config.perfect;
    const rate = Math.sqrt(kick/duration);
    function at(time) {
      const inside = Math.max(0,Math.min(duration,time+duration/2));
      const radius = Math.cosh(rate*inside) +
        rate*Math.sinh(rate*inside)*Math.max(0,time-duration/2);
      const angle = spin*speed*time;
      const c = Math.cos(angle), s = Math.sin(angle);
      return [0,0,radius*c,radius*s,-s,c];
    }
    const hz = 120, zero = Math.round(-start*hz);
    const samples = Array.from({length:zero+Math.round(end*hz)+1},(_,i)=>at((i-zero)/hz));
    return {at, samples, hz, zero};
  }

  return {initial, angle, stateAt, path, schedule, estimate, measure, turningPoints, controlled};
}

if (typeof module !== "undefined") module.exports = createPhysics;
