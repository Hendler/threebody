/* One unknown Newtonian point, off the triangle's plane. The inverse
 * receives only the three positions and readings, never the source. */
function detectorMath() {
  return typeof module==="undefined" ? triangleModel() : require("./triangle.js")();
}

function locateGravity(points, readings, noise, jump) {
  "use strict";
  const {add,sub,mul,dot,cross,norm,unit}=detectorMath();
  const indices=[[0,1],[1,2],[2,0]], planes=[], missing=[];
  const diff=rows=>indices.map(([i,j])=>sub(rows[i],rows[j]));
  const edge=diff(points), measured=diff(readings);
  const signal=Math.max(...measured.map(norm));
  const unavailable=(status,field)=>({estimate:null,inferredMass:null,bound:null,planes,status,field});
  if (signal<=noise) return unavailable("No signal resolved","No difference exceeds the pair error budget.");
  const raw=edge.map((e,i)=>cross(e,measured[i]));
  indices.forEach(([i,j],k)=>{
    if (norm(raw[k])<=Math.max(noise,1e-11*signal)*norm(edge[k])) missing.push(k);
    else planes.push({i,j,normal:unit(raw[k])});
  });
  let estimate, bound=null, status, field;
  if (missing.length && noise) {
    return unavailable("Too little information","The error budget can hide a plane. Try more precise readings.");
  }
  if (!missing.length) {
    const rows=planes.map(p=>p.normal);
    const dual=rows.map((_,i)=>cross(rows[(i+1)%3],rows[(i+2)%3]));
    const det=dot(rows[0],dual[0]);
    if (Math.abs(det)<1e-11) return unavailable("No unique intersection","The three planes are nearly dependent.");
    const columns=dual.map(v=>mul(v,1/det));
    estimate=columns.reduce((s,v,i)=>add(s,mul(v,dot(rows[i],points[i]))),[0,0,0]);
    if (noise) {
      const weights=columns.map((v,i)=>noise*norm(v)/norm(raw[i]));
      const shift=weights.reduce((s,w,i)=>s+w*norm(edge[i]),0);
      if (shift>=1) return unavailable("No stable fix","The plane orientations are too uncertain.");
      bound=weights.reduce((s,w,i)=>s+w*norm(cross(edge[i],sub(estimate,points[i]))),0)/(1-shift);
    }
    status="Three planes intersect";
    field=noise?"The bound uses the readings and the selected pair error.":"Each pair gives a plane through the source.";
  } else if (missing.length===1) {
    const [i,j]=indices[missing[0]], c=3-i-j;
    const n=unit(cross(planes[0].normal,planes[1].normal));
    const x=sub(points[i],points[c]), d=sub(readings[i],readings[c]);
    const perp=sub(x,mul(n,dot(x,n))), k=-dot(d,perp)/dot(perp,perp);
    const target=dot(add(d,mul(x,k)),n)/k;
    // Negative secant slope of |n - t*x|^3, monotone in signed inverse range.
    const slope=t=>{
      const r=norm(sub(n,mul(x,t)));
      return (2*dot(n,x)-t*dot(x,x))*(1+r+r*r)/(1+r);
    };
    let hi=1/norm(x);
    for (let m=0;m<60 && (slope(hi)>target || slope(-hi)<target);m++) hi*=2;
    let lo=-hi;
    for (let m=0;m<64;m++) {
      const mid=(lo+hi)/2;
      if (slope(mid)>target) lo=mid;
      else hi=mid;
    }
    estimate=add(points[c],mul(n,2/(hi+lo)));
    status="Two planes and one distance";
    field="The inverse-square law picks a single point on the line.";
  } else {
    if (missing.length!==3 || !jump) {
      return unavailable("Height unknown","Different heights and masses give these same readings.");
    }
    const k=-dot(edge[0],measured[0])/dot(edge[0],edge[0]);
    const axis=unit(cross(edge[0],edge[1])), ray=add(jump,mul(axis,k));
    // In this centered equilateral experiment the circumcenter is the origin.
    const arm=mul(points[0],-1);
    const offset=mul(ray,dot(arm,arm)/dot(ray,arm)), height=dot(offset,axis);
    const predicted=mul(offset,3*k*height/dot(offset,offset));
    if (norm(sub(ray,predicted))>1e-8*Math.abs(k) ||
        norm(sub(offset,add(arm,mul(axis,height))))>1e-8*norm(offset)) {
      return unavailable("Inconsistent kick","Check the change in relative jerk.");
    }
    estimate=add(points[0],offset);
    status="Height recovered";
    field="The kick gives a line from A through the source.";
  }
  const design=diff(points.map(p=>{
    const v=sub(estimate,p);
    return mul(v,norm(v)**-3);
  }));
  const inferredMass=design.reduce((s,d,i)=>s+dot(measured[i],d),0)/
    design.reduce((s,d)=>s+dot(d,d),0);
  if (!(inferredMass>0 && Number.isFinite(inferredMass))) {
    return unavailable("Unresolved","No finite positive mass fits the readings.");
  }
  return {estimate,inferredMass,planes,bound,status,field};
}

function detectorScenario(mode,pulse,noise) {
  "use strict";
  const {add,sub,mul,norm,dot}=detectorMath();
  const y=1/Math.sqrt(3), points=[[0,y,0],[-.5,-y/2,0],[.5,-y/2,0]];
  const truth=({offset:[.75,-.25,1.6],near:[.01,-.003,1.6],tie:[0,.6,1.6],
    axis:[0,0,1.6],none:null})[mode];
  const mass=truth ? .4 : null, offsets=[[1,0,0],[0,1,0],[0,0,-1]];
  // The simulated sensor supplies the remainder after internal gravity is removed.
  const readings=points.map((p,i)=>{
    const r=truth ? sub(truth,p) : [0,0,0];
    const g=truth ? mul(r,mass/norm(r)**3) : r;
    return add(g,mul(offsets[i],noise/2));
  });
  let jump=null;
  if (truth && pulse && !noise) {
    // Difference of gravity derivatives across an impulse at A, per unit kick.
    const r=sub(truth,points[0]);
    function jerk(kick) {
      const v=[-.12+y,.07,-.08-kick];
      return mul(sub(v,mul(r,3*dot(v,r)/dot(r,r))),mass/norm(r)**3);
    }
    jump=mul(sub(jerk(.01),jerk(0)),100);
  }
  const result=locateGravity(points,readings,noise,jump);
  const error=result.estimate && truth ? norm(sub(result.estimate,truth)) : null;
  return {points,truth,mass,error,...result};
}

if (typeof module!=="undefined") module.exports={detectorScenario,locateGravity};
