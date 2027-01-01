/* A perspective camera on the computed 3D coordinates. Moving the camera
 * never changes the physical positions, velocities, or angular momentum. */
function orbitScene(canvas, math, changed) {
  "use strict";
  const {add,sub,mul,dot,cross,norm,unit}=math;
  const ctx=canvas.getContext("2d",{alpha:false});
  const colors=["#63e5c4","#ffa274","#b1acff"];
  const X=[1,0,0], Y=[0,1,0], Z=[0,0,1], zero=[0,0,0];
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  let width=0,height=0,sky,zoom=1,right=X,up=Y,eye=Z;
  const orthogonal=n=>unit(cross(Math.abs(n[1])<.9 ? Y : Z,n));

  function resize() {
    const box=canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const ratio=Math.min(2,window.devicePixelRatio||1,1500/box.width);
    width=box.width;
    height=box.height;
    canvas.width=Math.round(width*ratio);
    canvas.height=Math.round(height*ratio);
    ctx.setTransform(canvas.width/width,0,0,canvas.height/height,0,0);
    sky=document.createElement("canvas");
    sky.width=canvas.width;
    sky.height=canvas.height;
    const g=sky.getContext("2d");
    g.scale(ratio,ratio);
    const shade=g.createRadialGradient(width*.47,height*.45,0,width*.5,height*.5,width*.73);
    shade.addColorStop(0,"#153545");
    shade.addColorStop(.58,"#0e2433");
    shade.addColorStop(1,"#071722");
    g.fillStyle=shade;
    g.fillRect(0,0,width+1,height+1);
    for (let i=1;i<width*height/1800;i++) {
      g.fillStyle="rgba(211,233,249,"+(.1+.34*(i%11)/10)+")";
      g.beginPath();
      g.arc((i*.61803399%1)*width,(i*i*.274931%1)*height,.35+(i%4)/6,0,Math.PI*2);
      g.fill();
    }
  }

  function look(direction,vertical) {
    eye=unit(direction);
    const sideways=cross(vertical,eye);
    right=norm(sideways)<1e-7 ? orthogonal(eye) : unit(sideways);
    up=cross(eye,right);
  }

  function view(name,frame,J) {
    const axis=norm(J)>1e-9 ? unit(J) : Z;
    const horizontal=orthogonal(axis);
    const side=cross(axis,horizontal);
    if (name==="above") look(axis,side);
    else if (name==="face") look(frame.plane.n || axis,sub(frame.q[2],frame.q[0]));
    else if (name==="edge") {
      const line=frame.plane.line || sub(frame.q[1],frame.q[0]);
      look(line,frame.plane.n || Z);
    } else {
      look(add(add(mul(horizontal,.38),mul(side,-.79)),mul(axis,.68)),axis);
      zoom=1;
    }
  }

  function turn(dx,dy) {
    const yaw=add(mul(eye,Math.cos(dx)),mul(right,-Math.sin(dx)));
    const pitch=add(mul(yaw,Math.cos(dy)),mul(up,Math.sin(dy)));
    look(pitch,add(mul(up,Math.cos(dy)),mul(yaw,-Math.sin(dy))));
    changed(true);
  }

  function magnify(factor) {
    zoom=clamp(zoom*factor,.55,3);
    changed(false);
  }

  const fingers=new Map();
  function separation() {
    const [a,b]=[...fingers.values()];
    return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y));
  }
  canvas.addEventListener("pointerdown",e=>{
    if (e.button!==0) return;
    fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove",e=>{
    const prev=fingers.get(e.pointerId);
    if (!prev) return;
    const distance=fingers.size===2 && separation();
    fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    const sensitivity=3/Math.min(width,height);
    if (distance) magnify(separation()/distance);
    else turn((e.clientX-prev.x)*sensitivity,(e.clientY-prev.y)*sensitivity);
  });
  for (const event of ["lostpointercapture","pointercancel","pointerup"]) {
    canvas.addEventListener(event,e=>fingers.delete(e.pointerId));
  }
  canvas.addEventListener("wheel",e=>{
    if (e.ctrlKey || e.metaKey || !canvas.matches(":focus")) return;
    e.preventDefault();
    magnify(Math.exp(-.002*clamp(e.deltaY,-100,100)));
  },{passive:false});
  canvas.addEventListener("keydown",e=>{
    const moves={ArrowLeft:[-.14,0],ArrowRight:[.14,0],ArrowUp:[0,-.14],ArrowDown:[0,.14]};
    if (moves[e.key]) turn(...moves[e.key]);
    else if (["+","=","-"].includes(e.key)) magnify(e.key==="-" ? .85 : 1.18);
    else return;
    e.preventDefault();
  });

  function projection(target,span) {
    const focal=.385*Math.min(width,height)*zoom/span;
    const distance=span*5.4;
    const center=[width/2,height*.51];
    ctx.drawImage(sky,0,0,width,height);
    ctx.lineCap="round";
    ctx.lineJoin="round";
    return p=>{
      const delta=sub(p,target), z=dot(delta,eye);
      const k=focal/(1-z/distance);
      return [center[0]+k*dot(delta,right),center[1]-k*dot(delta,up),z,k];
    };
  }

  function draw(run,index,options) {
    if (!sky || !width) return;
    const {frames,J,scale,m}=run, frame=frames[index], {q,plane}=frame;
    const target=q[options.follow] || zero;
    const span=scale*(options.follow<0 ? 1 : 1.85);
    const project=projection(target,span), focal=project(target)[3];
    // Translate every trail sample by the reference body's position at
    // that sample. In A's frame, A should leave a single stationary dot.
    const pastPoint=(sample,k)=>options.follow<0 ? sample.q[k] :
      add(target,sub(sample.q[k],sample.q[options.follow]));
    function path(points,stroke,weight=1,alpha=1,fill=null) {
      ctx.beginPath();
      points.forEach((p,i)=>{ const [x,y]=project(p); if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y); });
      ctx.globalAlpha=alpha;
      if (fill) {ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
      if (stroke) {ctx.lineWidth=weight;ctx.strokeStyle=stroke;ctx.stroke();}
      ctx.globalAlpha=1;
    }
    function disk(n,axis,r,tint,fill,grid) {
      const b=cross(n,axis);
      const loc=(x,y)=>add(mul(axis,r*x),mul(b,r*y));
      const ring=Array.from({length:81},(_,i)=>loc(Math.cos(i*Math.PI/40),Math.sin(i*Math.PI/40)));
      path(ring,tint,1,1,fill);
      if (!grid) return;
      for (let i=-5;i<=5;i++) {
        const x=i/6,y=Math.sqrt(1-x*x);
        path([loc(x,-y),loc(x,y)],tint,.8,.46);
        path([loc(-y,x),loc(y,x)],tint,.8,.46);
      }
    }

    const axis=norm(J)>1e-9 ? unit(J) : null;
    const ring=scale*1.11;
    if (options.line && plane.line && axis) {
      const v=orthogonal(axis), w=cross(axis,v);
      disk(axis,v,ring,"#fed18160","#ead49c06",false);
      for (let i=0;i<36;i++) {
        const angle=i*Math.PI/18, p=add(mul(v,Math.cos(angle)),mul(w,Math.sin(angle)));
        path([mul(p,ring),mul(p,ring*(i%9 ? .976 : .93))],"#ffe3aa",1,.42);
      }
      ctx.setLineDash([4,5]);
      path([mul(axis,-ring),mul(axis,ring)],"#ffdf97",1,.55);
      ctx.setLineDash([]);
    }
    if (options.past) {
      // Earlier, separate triangles show how the plane changes in 3D.
      for (let i=5;i>=1;i--) {
        const j=index-i*15;
        if (j>=0) path([0,1,2].map(k=>pastPoint(frames[j],k)),"#90e2e2",1,(6-i)*.09,"#6bbdc31c");
      }
    }
    if (options.plane && plane.n && !plane.lineup) {
      const dir=unit(sub(q[1],q[0]));
      disk(plane.n,dir,ring,"#72e2d959","#5cd4d41c",true);
    }
    if (options.trails) {
      for (let k=0;k<3;k++) {
        const count=Math.min(index,135);
        for (let a=0;a<count;a+=5) {
          const points=frames.slice(index-Math.min(count,a+5),index-a+1).map(f=>pastPoint(f,k));
          path(points,colors[k],2.35-a/95,(1-a/140)*.82);
        }
      }
    }
    if (options.triangle) {
      // Draw the independent arrows C → A and C → B. Their difference closes AB.
      path(q,null,1,1,"#a9e7ed24");
      ctx.setLineDash([5,4]);
      path([q[0],q[1]],"#dbf6fd",1.4,.8);
      ctx.setLineDash([]);
      for (let k=0;k<2;k++) {
        const start=q[2], end=q[k];
        path([start,end],"#e1faf7",1.8,.94);
        const tip=add(mul(start,.45),mul(end,.55));
        const [x,y]=project(tip), [u,v]=project(start);
        if (Math.hypot(x-u,y-v)<25) continue;
        ctx.save();
        ctx.translate(x,y);
        ctx.rotate(Math.atan2(y-v,x-u));
        ctx.strokeStyle="#ebfffb";ctx.lineWidth=1.55;
        ctx.beginPath();ctx.moveTo(-6,-3.5);ctx.lineTo(0,0);ctx.lineTo(-6,3.5);ctx.stroke();
        ctx.restore();
      }
    }
    if (options.line && plane.line) {
      const end=mul(plane.line,ring);
      path([mul(end,-1),end],"#ffb648",7,.15);
      path([mul(end,-1),end],"#ffdb88",2.4);
      for (const t of [-1,1]) {
        const [x,y]=project(mul(end,t));
        ctx.fillStyle="#ffdb88"; ctx.beginPath(); ctx.arc(x,y,3.2,0,Math.PI*2); ctx.fill();
      }
    }
    const [x0,y0]=project(zero);
    ctx.strokeStyle="#f6ffffcc";ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(x0-4,y0);ctx.lineTo(x0+4,y0);
    ctx.moveTo(x0,y0-4);ctx.lineTo(x0,y0+4);ctx.stroke();

    const bodies=q.map((p,i)=>({i,p:project(p)})).sort((a,b)=>a.p[2]-b.p[2]);
    for (const {i,p:[x,y,,k]} of bodies) {
      const radius=clamp(Math.min(width,height)*.030,8,15)*(k/focal)*Math.cbrt(m[i]);
      const color=colors[i];
      const halo=ctx.createRadialGradient(x,y,radius,x,y,radius*2.6);
      halo.addColorStop(0,color+"38");halo.addColorStop(1,color+"00");
      ctx.fillStyle=halo;ctx.fillRect(x-3*radius,y-3*radius,6*radius,6*radius);
      const light=ctx.createRadialGradient(x-radius*.36,y-radius*.42,0,x-radius*.15,y-radius*.12,radius*1.22);
      light.addColorStop(0,"#fcfffd");light.addColorStop(.32,color);
      light.addColorStop(.72,color);light.addColorStop(1,"#162833");
      ctx.fillStyle=light;ctx.strokeStyle=color;ctx.lineWidth=1;
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();ctx.stroke();
    }
    if (options.labels) {
      ctx.font="600 14px ui-sans-serif, system-ui, sans-serif";ctx.textAlign="center";
      for (const {i,p:[x,y,,k]} of bodies) {
        const a=Math.atan2(y-y0,x-x0);
        const offset=12+clamp(Math.min(width,height)*.03,8,15)*(k/focal)*Math.cbrt(m[i]);
        const tx=x+Math.cos(a)*offset,ty=y+Math.sin(a)*offset+5;
        ctx.strokeStyle="#0c202f";ctx.lineWidth=3.5;ctx.strokeText("ABC"[i],tx,ty);
        ctx.fillStyle=colors[i];ctx.fillText("ABC"[i],tx,ty);
      }
    }
    // World axes remain fixed when the viewer moves.
    const size=width>500?24:17,cx=size+24,cy=height-size-23;
    ctx.font="11px ui-monospace, monospace"; ctx.textAlign="center";
    [X,Y,Z].forEach((p,i)=>{
      const x=dot(p,right),y=-dot(p,up);
      if (x*x+y*y<.02) return;
      ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx+x*size,cy+y*size);
      ctx.strokeStyle="#90afbcb0";ctx.lineWidth=1.3;ctx.stroke();
      ctx.fillStyle="#d0e5e9";ctx.fillText("xyz"[i],cx+x*(size+9),cy+y*(size+9)+3);
    });
  }
  return {resize,draw,view,magnify,projection};
}
