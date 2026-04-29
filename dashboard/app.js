import{initializeApp}from"https://www.gstatic.com/firebasejs/10.12.0/firebase-app.js";
import{getDatabase,ref,onValue,query,limitToLast}from"https://www.gstatic.com/firebasejs/10.12.0/firebase-database.js";

const app=initializeApp({
  apiKey:"AIzaSyAIbJXv0Idkyq_V3fj8ulJ9344GLvKVurI",
  authDomain:"ev-priority-sys-001.firebaseapp.com",
  databaseURL:"https://ev-priority-sys-001-default-rtdb.asia-southeast1.firebasedatabase.app",
  projectId:"ev-priority-sys-001",
  storageBucket:"ev-priority-sys-001.firebasestorage.app",
  messagingSenderId:"507139522006",
  appId:"1:507139522006:web:058218d7384e912526b877"
});
const db=getDatabase(app);
const $=id=>document.getElementById(id);
const JNS=['J1','J2','J3'];
let active='J1',jData={},hist=[],sysStart=0;
let currentPanel='overview';

// BUG 5: Firebase error handler
function fbErr(error){
  console.error('Firebase read error:',error);
  $('lt').textContent='Connection error — retrying...';
  $('lb').classList.add('off');
}

function setLive(){$('lb').classList.remove('off');$('lt').textContent='Live — Firebase Connected'}

// Nav
document.querySelectorAll('.nav-item').forEach(el=>{
  el.addEventListener('click',()=>{
    document.querySelectorAll('.nav-item').forEach(n=>n.classList.remove('active'));
    el.classList.add('active');
    currentPanel=el.dataset.panel;
    document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
    const target=$('panel-'+currentPanel);
    if(target)target.classList.add('active');
  });
});

// Junction tabs
JNS.forEach(j=>{
  const t=document.createElement('div');
  t.className='tab'+(j===active?' active':'');
  t.textContent=j;t.id='t-'+j;
  t.onclick=()=>{active=j;document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));t.classList.add('active');$('mJid').textContent=j;$('mLabel').textContent=j;upUI(jData[j]||{})};
  $('tabs').appendChild(t);
});

// Listen junctions (BUG 5: error callback added)
JNS.forEach(j=>{
  onValue(ref(db,`/junctions/${j}`),s=>{
    setLive();const d=s.val();if(!d)return;jData[j]=d;
    const tb=$('t-'+j);if(tb){d.ambulance_detected?tb.classList.add('alert'):tb.classList.remove('alert')}
    let a=0;JNS.forEach(x=>{if(jData[x]?.ambulance_detected)a++});$('sAlerts').textContent=a;
    if(j===active)upUI(d);
  },fbErr);
});

// Listen history (BUG 5: error callback added)
JNS.forEach(j=>{
  onValue(query(ref(db,`/history/${j}`),limitToLast(50)),s=>{
    setLive();const d=s.val();if(!d)return;
    Object.values(d).forEach(e=>{e._j=j;const k=e.timestamp+j;if(!hist.find(h=>(h.timestamp+h._j)===k))hist.push(e)});
    hist.sort((a,b)=>(b.timestamp||'').localeCompare(a.timestamp||''));
    renderHist();upStats();
  },fbErr);
});

// Listen violations (BUG 5: error callback added)
onValue(ref(db,'/violations'),s=>{
  const d=s.val();if(!d)return;
  const today=new Date().toISOString().split('T')[0];
  const items=Object.values(d).filter(v=>v&&typeof v==='object');
  const todayV=items.filter(v=>(v.timestamp||'').startsWith(today));
  $('vCountToday').textContent=todayV.length;
  $('sViolations').textContent=items.length;
  renderViolations(items.reverse().slice(0,50));
},fbErr);

// Listen watchlist alerts (BUG 5: error callback added)
onValue(ref(db,'/watchlist_alerts'),s=>{
  const d=s.val();if(!d)return;
  const items=Object.values(d).filter(v=>v&&typeof v==='object');
  const latest=items[items.length-1];
  if(latest&&latest.plate){
    const el=$('watchlistBanner');
    if(el){el.textContent=`🚨 WATCHLIST: ${latest.plate} at ${latest.junction}`;el.style.display='block';
    setTimeout(()=>el.style.display='none',15000)}
  }
},fbErr);

// Listen ambulance history (BUG 5: error callback added)
onValue(ref(db,'/ambulance_history'),s=>{
  const d=s.val();if(!d)return;
  const items=Object.values(d).filter(v=>v&&typeof v==='object');
  items.sort((a,b)=>(b.timestamp||'').localeCompare(a.timestamp||''));
  renderAmbulanceHistory(items.slice(0,50));
},fbErr);

// Listen ambulance stats (BUG 5: error callback added)
onValue(ref(db,'/ambulance_stats'),s=>{
  const d=s.val();if(!d)return;
  $('ambToday').textContent=d.total_detections_today||0;
  $('ambAlltime').textContent=d.total_detections_alltime||0;
  $('ambAvgRT').textContent=(d.avg_response_time_ms||0)+'ms';
  $('ambAvgConf').textContent=d.avg_confidence?((d.avg_confidence*100).toFixed(0)+'%'):'—';
  $('ambBusyJunc').textContent=d.busiest_junction||'—';
},fbErr);

// Listen traffic analytics (BUG 5: error callback added)
JNS.forEach(j=>{
  onValue(ref(db,`/traffic_analytics/${j}`),s=>{
    const d=s.val();if(!d)return;
    if(j===active)renderTrafficAnalytics(d,j);
  },fbErr);
});

// Listen signal timings (BUG 5: error callback added)
JNS.forEach(j=>{
  onValue(ref(db,`/signal_timings/${j}`),s=>{
    const d=s.val();if(!d)return;
    if(j===active&&d.green_remaining_s!==undefined){
      $('sigCountdown').textContent=Math.ceil(d.green_remaining_s)+'s';
      $('sigLane').textContent=(d.current_green_lane||'—').toUpperCase();
    }
  },fbErr);
});

// IMPROVEMENT 6: only start counting after sysStart received
onValue(ref(db,'/system'),s=>{
  const d=s.val();
  if(d?.started_at)sysStart=new Date(d.started_at).getTime();
},fbErr);

function upUI(d){
  const det=d.ambulance_detected,info=d.ambulance_info||{};
  $('dStat').className='ds '+(det?'ds-alert':'ds-ok');
  $('dText').textContent=det?`🚨 AMBULANCE — Lane: ${(d.lane||'').toUpperCase()}`:'Monitoring — No ambulance';
  ['north','south','east','west'].forEach(dir=>{
    const s=d.signal_status?.[dir]||'RED';
    $('s'+dir[0].toUpperCase()).className='sig s-'+dir[0]+' '+(s==='GREEN'?'g':'r');
    $('a'+dir[0].toUpperCase()).classList.toggle('on',det&&d.lane===dir);
  });
  $('iLane').textContent=det?(d.lane||'—').toUpperCase():'—';
  $('iConf').textContent=d.confidence?(d.confidence*100).toFixed(0)+'%':'—';
  $('iType').textContent=det?(info.type||'—'):'—';
  $('iCol').textContent=det?(info.color||'—'):'—';
  $('iTxt').textContent=det?(info.text_detected||'—'):'—';
  $('iPri').textContent=d.priority||'—';
  $('iTs').textContent=d.timestamp?new Date(d.timestamp).toLocaleString('en-IN'):'—';
  const m=(d.detection_method||'').toUpperCase();
  $('bY').className='badge'+(m.includes('YOLO')?' on':'');
  $('bO').className='badge'+(m.includes('OCR')?' on':'');
  $('bS').className='badge'+(m.includes('SYMBOL')?' on':'');
  $('bC').className='badge'+(m.includes('COLOR')?' on':'');
}

function renderHist(){
  if(!hist.length){$('hBody').innerHTML='<tr><td colspan="7" class="empty">No detections yet</td></tr>';return}
  $('hBody').innerHTML=hist.slice(0,50).map(e=>{
    const t=e.timestamp?new Date(e.timestamp).toLocaleTimeString('en-IN'):'—';
    const c=e.confidence?(e.confidence*100).toFixed(0):0;
    return`<tr><td>${t}</td><td>${e._j}</td><td><span class="lt">${(e.lane||'—').toUpperCase()}</span></td><td>${c}% <span class="cb" style="width:${c*.5}px"></span></td><td>${e.detection_method||'—'}</td><td>${e.ambulance_type||'—'}</td><td>${e.text_detected||'—'}</td></tr>`;
  }).join('');
}

function renderViolations(items){
  const tb=$('vBody');if(!tb)return;
  if(!items.length){tb.innerHTML='<tr><td colspan="5" class="empty">No violations</td></tr>';return}
  tb.innerHTML=items.map(v=>{
    const t=v.timestamp?new Date(v.timestamp).toLocaleString('en-IN'):'—';
    return`<tr><td style="color:var(--red);font-weight:600">${v.plate||'—'}</td><td>${v.violation_type||'—'}</td><td>${v.junction||'—'}/${v.lane||'—'}</td><td>${t}</td><td>${v.confidence?(v.confidence*100).toFixed(0)+'%':'—'}</td></tr>`;
  }).join('');
}

// BUG 6: handle multiple possible field names for speed
function renderAmbulanceHistory(items){
  const tb=$('ambBody');if(!tb)return;
  if(!items.length){tb.innerHTML='<tr><td colspan="6" class="empty">No ambulance detections</td></tr>';return}
  tb.innerHTML=items.map(e=>{
    const t=e.timestamp?new Date(e.timestamp).toLocaleTimeString('en-IN'):'—';
    const spd=e.speed_kmh||e.speedKmh||e.speed||'—';
    return`<tr><td>${t}</td><td>${e.junction||'—'}</td><td>${e.confidence?((e.confidence*100).toFixed(0)+'%'):'—'}</td><td>${e.detection_method||'—'}</td><td>${spd}</td><td>${e.green_corridor_activated?'<span style="color:var(--green)">✓ YES</span>':'NO'}</td></tr>`;
  }).join('');
}

function renderTrafficAnalytics(d,jid){
  $('tJunction').textContent=jid;
  $('tVPM').textContent=d.vehicles_per_minute||0;
  $('tCurrent').textContent=d.current_vehicles_in_frame||0;
  $('tSpeed').textContent=(d.avg_speed_kmh||0)+' km/h';
  const lvl=d.congestion_level||'LOW';
  const ce=$('tCongestion');
  ce.textContent=lvl;
  ce.className='cong-badge cong-'+lvl.toLowerCase();
  const bd=d.vehicle_breakdown||{};
  $('tCars').textContent=bd.cars||0;
  $('tTrucks').textContent=bd.trucks||0;
  $('tBikes').textContent=bd.bikes||0;
  $('tAmbs').textContent=bd.ambulances||0;
}

function upStats(){
  const today=new Date().toISOString().split('T')[0];
  const td=hist.filter(e=>e.date===today||(e.timestamp||'').startsWith(today));
  $('sToday').textContent=td.length;
  if(td.length){const avg=td.reduce((s,e)=>s+(e.confidence||0),0)/td.length;$('sConf').textContent=(avg*100).toFixed(0)+'%'}
}

// Vehicle lookup
$('vehSearchBtn')?.addEventListener('click',()=>{
  const plate=$('vehSearchInput').value.trim().toUpperCase();
  if(!plate)return;
  onValue(ref(db,`/vehicles/${plate}`),s=>{
    const d=s.val();
    const r=$('vehResult');
    if(!d){r.innerHTML='<div class="empty">Vehicle not found</div>';return}
    r.innerHTML=`
      <div class="ig">
        <div class="ii"><div class="il">Plate</div><div class="iv" style="color:var(--accent)">${plate}</div></div>
        <div class="ii"><div class="il">Type</div><div class="iv">${d.vehicle_type||'—'}</div></div>
        <div class="ii"><div class="il">First Seen</div><div class="iv" style="font-size:11px">${d.first_seen?new Date(d.first_seen).toLocaleString('en-IN'):'—'}</div></div>
        <div class="ii"><div class="il">Last Seen</div><div class="iv" style="font-size:11px">${d.last_seen?new Date(d.last_seen).toLocaleString('en-IN'):'—'}</div></div>
        <div class="ii"><div class="il">Sightings</div><div class="iv">${d.total_sightings||0}</div></div>
        <div class="ii"><div class="il">Violations</div><div class="iv" style="color:${d.violations>0?'var(--red)':'var(--green)'}">${d.violations||0}</div></div>
        <div class="ii"><div class="il">Avg Speed</div><div class="iv">${d.average_speed||0} km/h</div></div>
        <div class="ii"><div class="il">Status</div><div class="iv" style="color:${d.status==='normal'?'var(--green)':'var(--red)'}">${(d.status||'normal').toUpperCase()}</div></div>
      </div>
      <div style="margin-top:10px"><div class="il">Junctions Visited</div><div class="mb" style="margin-top:4px">${(d.junctions_visited||[]).map(j=>`<span class="badge on">${j}</span>`).join('')||'—'}</div></div>`;
  },{onlyOnce:true});
});

// Violation search
$('violSearchBtn')?.addEventListener('click',()=>{
  const plate=$('violSearchInput').value.trim().toUpperCase();
  if(!plate)return;
  onValue(ref(db,'/violations'),s=>{
    const d=s.val();if(!d)return;
    const items=Object.values(d).filter(v=>v&&v.plate&&v.plate.includes(plate));
    renderViolations(items.reverse().slice(0,20));
  },{onlyOnce:true});
});

// Export CSV
$('exportCSV')?.addEventListener('click',()=>{
  onValue(ref(db,'/violations'),s=>{
    const d=s.val();if(!d)return;
    const items=Object.values(d).filter(v=>v&&typeof v==='object');
    let csv='Plate,Type,Junction,Lane,Timestamp,Confidence\n';
    items.forEach(v=>{csv+=`${v.plate||''},${v.violation_type||''},${v.junction||''},${v.lane||''},${v.timestamp||''},${v.confidence||''}\n`});
    const blob=new Blob([csv],{type:'text/csv'});
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);
    a.download='violations_export.csv';a.click();
  },{onlyOnce:true});
});

// IMPROVEMENT 6: uptime only counts after sysStart is received
setInterval(()=>{
  if(!sysStart)return;
  const d=Date.now()-sysStart,h=Math.floor(d/36e5),m=Math.floor(d%36e5/6e4);
  $('sUp').textContent=`${h}h ${String(m).padStart(2,'0')}m`;
},1000);
