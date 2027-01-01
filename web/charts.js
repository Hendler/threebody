/* Small SVG plots. The angle data are also available in the readings table. */
function charts(physics) {
  const colors = ["#007569", "#b8461f"];
  function line(x1,y1,x2,y2,stroke="#c6d1ca",dash="") {
    return '<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+
      '" stroke="'+stroke+'" stroke-dasharray="'+dash+'"/>';
  }
  function text(x,y,label,anchor="middle") {
    return '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+label+'</text>';
  }
  function curve(points,color,dashed) {
    return '<path d="M'+points.map(p=>p.map(x=>x.toFixed(3)).join(",")).join(" L")+
        '" fill="none" stroke="'+color+'" stroke-width="2.2" stroke-linejoin="round"'+
        (dashed?' stroke-dasharray="5 4"':'')+'/>';
  }
  function marker(x,y,i) {
    return i===0 ? '<circle cx="'+x+'" cy="'+y+'" r="4" fill="'+colors[i]+'"/>' :
       '<rect x="'+(x-4)+'" y="'+(y-4)+'" width="8" height="8" fill="none" stroke="'+colors[i]+'" stroke-width="2"/>';
  }
  function readings(element,plan,results,air) {
    if (!plan) {
      element.innerHTML = text(250,92,"Apply a radial push to take readings.");
      return;
    }
    const micro = v => (v-Math.PI/3)*1e6;
    const times = Array.from({length:81},(_,i)=>plan.far*(i-40)/40);
    const tracks = [1,-1].map(spin=>times.map(t=>
      micro(physics.angle(physics.stateAt(t,spin,plan.kick,air,plan.duration,plan.profile)))));
    const max = Math.max(.01,...tracks.flat().map(Math.abs));
    const top = Number(max.toPrecision(2));
    const x = t=>277+206*t/plan.far, y = v=>92-66*v/top;
    const label = value=>value.toLocaleString("en-US",{maximumSignificantDigits:2});
    let plot = "";
    if(plan.duration){
      const half=Math.min(plan.far,plan.duration/2);
      const edge=plan.profile==="tent" ? 17+144*half/(plan.duration/2) : 17;
      plot+='<path d="M'+x(-half)+',161 L'+x(-half)+','+edge+' L277,17 L'+
        x(half)+','+edge+' L'+x(half)+',161 Z" fill="#f1e2bd"/>';
    }
    for (const d of [-top,0,top]) {
      plot += line(63,y(d),493,y(d)) + text(55,y(d)+4,label(d),"end");
    }
    plot += line(277,17,277,161,"#51666a","3 3")+text(277,11,"Push");
    plan.times.forEach(t=>{plot+=line(x(t),17,x(t),161,"#c0c9b9","2 3")});
    plot+=text(x(-plan.far),182,"−b")+text(x(-plan.near),182,"−a")+
      text(277,182,"0")+text(x(plan.near),182,"+a")+text(x(plan.far),182,"+b");
    tracks.forEach((values,i)=>{
      plot+=curve(times.map((t,j)=>[x(t),y(values[j])]),colors[i],i===1);
      plan.times.forEach((t,j)=>{plot+=marker(x(t),y(micro(results[i].readings[j])),i)});
    });
    element.innerHTML=plot;
  }

  // Extremal for the continuous-record lower bound. The reflected cubic
  // also covers a tent whose push is still active past the last reading.
  function extremal(x,d,{a,b,s},profile) {
    const t=Math.abs(x), sign=Math.sign(x), tent=profile==="tent";
    const length=tent && b<d ? b-s*b/d*(2-b/d) : b-s;
    if(t>b){
      const kappa=tent && b<d ? 1-2*s/d*(1-b/d) : 1;
      const period=4*length/kappa;
      const phase=(t-b)%period;
      const z=Math.min(phase,period-phase);
      return sign*(1-z*z*(3*length-kappa*z)/2);
    }
    if(t<d){
      if(tent) {
        const slope=1.5*a*a-3*s*(a<d ? a*a/d*(1-a/(3*d)) : a-d/3);
        return sign*(slope*t+(s/d-.5)*t**3-s*t**4/(4*d*d));
      }
      if(d>1) return sign*(t/a)*((t/a)**2-3)/2;
      return sign*((s-d)*t*t/d-3*(s*(s-d)-1))*t/2;
    }
    const z=t-b;
    return sign*(1-z*z*(3*length+z)/2);
  }
  function limit(element, hidden, plan) {
    const d=plan.duration/(2*plan.h), points=physics.turningPoints(d,plan.profile);
    const {a,b}=points;
    const x = s => 270+s*174/b, y = s => 96-64*s;
    const axis = Array.from({length:281},(_,i)=>214*b/174*(i-140)/140);
    let plot = '<rect x="56" y="32" width="428" height="128" fill="#dde9e1"/>';
    plot += text(48,36,"+ε","end")+text(48,100,"90°","end")+text(48,164,"−ε","end");
    for (const value of [1,0,-1]) plot+=line(56,y(value),484,y(value),"#9cb9ad","4 3");
    plot+=line(270,21,270,174,"#5c7774","3 3")+text(270,15,"Push");
    [-b,-a,a,b].forEach((s,i)=>{
      plot+=text(x(s),196,["−b","−a","+a","+b"][i])+line(x(s),29,x(s),171,"#9cb9ad","2 3");
    });
    if (hidden) {
      plot+=curve([[56,96],[484,96]],"#152f37",false);
      plot+=text(329,81,"Both read 90°");
    } else {
      [1,-1].forEach((sign,i)=>{
        plot+=curve(axis.map(s=>[x(s),y(extremal(s,d,points,plan.profile)*sign)]),colors[i],i===1);
        for (const s of [-b,-a,a,b]) plot+=marker(x(s),y(extremal(s,d,points,plan.profile)*sign),i);
      });
    }
    element.innerHTML=plot;
  }
  return {readings,limit};
}
