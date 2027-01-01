/* Renderer shared by both trials. All positions come from the integrated paths. */
function createSky(canvas, controlled = false) {
  const ctx = canvas.getContext("2d", {alpha:true});
  if (!ctx) throw new Error("This browser could not open the 2D animation.");
  const colors = [
    {light:"#7cf2d4", middle:"#20b59d", dark:"#0c514e", rgb:"115,235,207"},
    {light:"#ffb482", middle:"#e97840", dark:"#783324", rgb:"255,173,121"}
  ];
  const neutral = {light:"#f6faf8", middle:"#becdd1", dark:"#526877", rgb:"206,224,228"};
  const tau = 2*Math.PI;
  let width=0, height=0;

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio||1, 1.75);
    width = rect.width;
    height = rect.height;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
  }

  function circle(x,y,r) {
    ctx.beginPath();
    ctx.arc(x,y,r,0,tau);
  }

  function sphere(x,y,r,color) {
    const halo = ctx.createRadialGradient(x,y,r,x,y,3*r);
    halo.addColorStop(0,"rgba("+color.rgb+",.18)");
    halo.addColorStop(1,"rgba("+color.rgb+",0)");
    ctx.fillStyle = halo;
    circle(x,y,3*r);
    ctx.fill();
    const surface = ctx.createRadialGradient(x-.38*r,y-.48*r,.04*r,x,y,r*1.1);
    surface.addColorStop(0,"#ffffff");
    surface.addColorStop(.26,color.light);
    surface.addColorStop(.68,color.middle);
    surface.addColorStop(1,color.dark);
    ctx.fillStyle = surface;
    circle(x,y,r);
    ctx.fill();
    ctx.strokeStyle = color.light;
    ctx.lineWidth = .65;
    ctx.stroke();
  }

  function drawTrial(trial, index, time, kick, scale, shift) {
    const color = colors[index];
    const w = width/2, h = height;
    const compact = w < 270;
    const cx = w/2-shift*scale, cy = h/2+2;
    const bodySize = compact ? 5.8 : Math.min(10.4, w/38);
    const screen = (y,i) => [cx+scale*y[2*i],cy-scale*y[2*i+1]];
    const state = trial.at(time);
    const [A,B,C] = [0,1,2].map(i=>screen(state,i));
    ctx.save();
    ctx.translate(w*index,0);
    ctx.beginPath();
    ctx.rect(0,0,w,h);
    ctx.clip();

    // Dotted grid and the original unforced circular orbit provide scale.
    ctx.fillStyle = "#a9c6cd29";
    const gap = Math.max(19,scale/5);
    for (let x=cx%gap; x<w; x+=gap) {
      for (let y=cy%gap; y<h; y+=gap) ctx.fillRect(x,y,1.3,1.3);
    }
    ctx.strokeStyle = "#b7d6dc39";
    ctx.lineWidth = 1;
    ctx.setLineDash([2,5]);
    circle(cx,cy,controlled ? scale : scale/Math.sqrt(3));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(cx-4,cy);
    ctx.lineTo(cx+4,cy);
    ctx.moveTo(cx,cy-4);
    ctx.lineTo(cx,cy+4);
    ctx.stroke();

    // Recent trails follow actual samples, including the change of velocity at 0.
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    const end = Math.floor(trial.zero+time*trial.hz);
    const start = Math.max(0,end-Math.round(trial.hz*1.08));
    for(let i=0; i<3 && start<end; ++i) {
      const from = screen(trial.samples[start],i), to = screen(state,i);
      const tail = ctx.createLinearGradient(...from,...to);
      tail.addColorStop(0,"rgba("+color.rgb+",0)");
      tail.addColorStop(.65,"rgba("+color.rgb+",.48)");
      tail.addColorStop(1,color.light);
      ctx.strokeStyle = tail;
      ctx.beginPath();
      ctx.moveTo(...from);
      for (let j=start+3; j<=end; j+=3) ctx.lineTo(...screen(trial.samples[j],i));
      ctx.lineTo(...to);
      ctx.globalAlpha = .14;
      ctx.lineWidth = compact ? 5 : 9;
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.lineWidth = compact ? 1.65 : 2.4;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(...A);
    ctx.lineTo(...B);
    ctx.lineTo(...C);
    ctx.closePath();
    ctx.fillStyle = "rgba("+color.rgb+",.047)";
    ctx.fill();
    ctx.lineWidth = compact ? 1.1 : 1.5;
    ctx.strokeStyle = "rgba("+color.rgb+",.77)";
    ctx.stroke();

    // All presets keep the triangle oriented counterclockwise in world space.
    const ab = Math.atan2(B[1]-A[1],B[0]-A[0]);
    const ac = Math.atan2(C[1]-A[1],C[0]-A[0]);
    const radius = Math.min(compact ? 20 : 36,scale*.225);
    ctx.beginPath();
    ctx.moveTo(...A);
    ctx.arc(...A,radius,ab,ac,true);
    ctx.closePath();
    ctx.fillStyle = "rgba("+color.rgb+",.3)";
    ctx.fill();
    ctx.strokeStyle = color.light;
    ctx.beginPath();
    ctx.arc(...A,radius,ab,ac,true);
    ctx.lineWidth = 2;
    ctx.stroke();

    const centroid = [(A[0]+B[0]+C[0])/3, (A[1]+B[1]+C[1])/3];
    ctx.textAlign="center";
    ctx.textBaseline="middle";
    ctx.font = "600 "+(compact?12:15)+"px -apple-system, BlinkMacSystemFont, Arial, sans-serif";
    [A,B,C].forEach(([x,y],i)=>{
      const r = bodySize*(i===1 ? 1.17 : 1);
      const dir = Math.atan2(y-centroid[1],x-centroid[0]);
      const offset = r+(compact ? 11 : 15);
      const tx = Math.max(10,Math.min(w-10,x+Math.cos(dir)*offset));
      const ty = Math.max(36,Math.min(h-33,y+Math.sin(dir)*offset));
      sphere(x,y,r,i===1 ? color : neutral);
      ctx.fillStyle = i===1 ? color.light : "#f5fafc";
      ctx.strokeStyle="#102834";
      ctx.lineWidth=3;
      ctx.strokeText("ABC"[i],tx,ty);
      ctx.fillText("ABC"[i],tx,ty);
    });

    if (kick > 0 && time >= -.04 && time < .22) {
      // The arrow is a marker of the initial impulse, not a continuous thrust.
      ctx.save();
      ctx.globalAlpha = Math.min(1,(.22-time)/.12);
      ctx.translate(...B);
      ctx.rotate(ab);
      ctx.strokeStyle="#ffdb88";
      ctx.lineWidth=2.2;
      const len = Math.min(w-B[0]-7,bodySize*(2.5+kick*1.8));
      ctx.beginPath();
      ctx.moveTo(bodySize*1.52,0);
      ctx.lineTo(len,0);
      ctx.lineTo(len-5,-4);
      ctx.moveTo(len,0);
      ctx.lineTo(len-5,4);
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();
  }

  function paint(paths, time, kick) {
    if (!width || !height) return;
    const w = width/2;
    const shift = controlled ? .15 : kick*Math.max(0,time)/2;
    const pad = w < 270 ? 24 : 38;
    const scale = controlled
      ? Math.max(1,Math.min((w-2*pad)/2.4,(height-95)/3.15))
      : Math.max(1,Math.min((w-2*pad)/(1.36+2*shift),(height-2*pad-47)/1.5));
    ctx.clearRect(0,0,width,height);
    paths.forEach((trial,i)=>drawTrial(trial,i,time,kick,scale,shift));
  }
  resize();
  return {resize,paint};
}
