// Shared M5 ranker. The caller supplies the vocabulary and paper evidence.
'use strict';
/* One local ranker shared by the offline page, optional answer service and tests. */
function createSearch(db) {
  const norm=s=>String(s??'').normalize('NFKC').toLowerCase().replace(/[‐‑–—−]/g,'-').replace(/\s+/g,' ').trim();
  const fold=xs=>norm(xs.join('\n'));
  const unique=a=>[...new Set(a)];
  const linkOK=(l,w)=>l && (['直接关联','全文支持'].includes(l.state)||(w&&l.broad));
  const types=['直接测量','物理推导','统计关联','机制解释'];
  const roles=['观测','运行','复用输出','执行','输入','分析','验证','判据','核心对象'];
  const regions=['阿蒙森海','罗斯海','威德尔海','北冰洋','南大洋','德雷克海峡','南极半岛','北大西洋','南大西洋','北太平洋','南太平洋','普里兹湾','白令海','楚科奇海','波弗特海','格陵兰海','弗拉姆海峡','南极','北极','西北太平洋','东北太平洋','西南太平洋','东南太平洋','印度洋','赤道太平洋','巴伦支海','拉布拉多海','西南极','东南极','东南极洲','西南极洲','南极洲'];
  const geos={};
  for (const [k,v] of Object.entries(db.vocab.objects)) if(v.family==='海域')geos[k]=v.zh;
  const extras={
    'Argo':['Argo浮标','Argo剖面'],'CTD':['温盐深','温盐深剖面仪'],'mooring':['锚系','潜标','系泊观测','锚碇观测','系泊'],
    'ocean glider':['水下滑翔机','海洋滑翔机','滑翔机'],'MEOP':['海豹观测','海豹剖面'],'ULS':['上视声呐','上视声纳'],
    'spectral analysis':['谱分析','功率谱分析'],'linear regression':['线性回归'],'wavelet analysis':['小波分析'],
    'Lagrangian tracking':['拉格朗日追踪'],'OMP':['最优多参数分析'],'optimal interpolation':['最优插值'],
    'EKE':['涡动能'],'AAIW':['南极中层水'],'SST':['海表水温','海表温度','海面温度'],'MLD':['混合层厚度','混合层深'],
    'SIC':['海冰浓度','海冰密集度'],'SSH':['海表高度'],'winter water':['冬季水','WW'],'Kuroshio':['黑潮'],
    'ocean stratification':['海洋层结','海水层结'],'PF':['南极极锋'],'ACC':['南极绕极流'],'ocean circulation':['海洋环流'],
    'downwelling':['下沉流'],'WW':['冬季水']
  };
  const aliases=[];
  function add(kind,value,words){
    for(const token of unique(words.map(norm).filter(t=>t.length>1))) aliases.push({kind,value,token});
  }
  for(const [kind,lex] of Object.entries(db.vocab)){
    for(const [name,item] of Object.entries(lex)){
      add(kind,name,[name,...item.aliases,...item.zh.split('、'),...(extras[name]||[])]);
    }
  }
  add('type','直接测量',['直接测量','原位实测','现场实测','直接观测','in situ measurement']);
  add('type','物理推导',['物理推导','物理推算','推算','反演得到','诊断计算','derive','derived']);
  add('type','统计关联',['统计关联','相关性','滞后相关','统计关系','correlation']);
  add('type','机制解释',['机制解释','物理机制','作用机制','机制','mechanism']);
  add('role','运行',['自己运行','自行运行','实际运行','作者运行','运行','ran the model']);
  add('role','复用输出',['复用输出','复用模式输出','使用已有输出','使用现成输出']);
  add('role','验证',['用作验证','用于验证','作为验证','对照验证']);
  add('role','输入',['作为强迫','作为输入','强迫场']);
  add('role','判据',['判据','识别标准','判别标准','水团定义','水团判定','水团阈值','criteria']);
  add('role','核心对象',['核心对象','主要研究对象']);
  for(const r of regions)add('region',r,[r]);
  aliases.sort((a,b)=>b.token.length-a.token.length);
  const cache=new WeakMap();
  function index(p){
    if(!cache.has(p))cache.set(p,fold([p.title,p.id,p.year,p.journal,p.doi,...p.regions,...p.time_range,
      ...p.proof.map(e=>e[1]),...p.links.flatMap(l=>[l.why,...l.tags.map(t=>t.why)]),...p.article.map(t=>t.why)]));
    return cache.get(p);
  }
  function parse(raw,opts={}){
    const q={methods:[],objects:[],criteria:[],region:[],role:[],type:[],literals:[],ids:[],skip:[],rest:[],warnings:[]};
    let s=norm(raw);
    s=s.replace(/["“]([^"”]+)["”]/g,(_,v)=>{q.literals.push(v);return ' ';})
       .replace(/(?:#|编号\s*)(\d{1,4})(?!\d)/g,(_,v)=>{q.ids.push(v.padStart(4,'0'));return ' ';});
    if(/^\d{4}$/.test(s.trim())){q.ids.push(s.trim());s='';}
    const criterion=opts.role==='判据'||/判据|判别标准|水团定义|识别标准|水团阈值|水团判定|criteria/.test(s);
    const used=new Set(),mask=Array.from({length:s.length},()=>false);
    for(let {kind,value,token} of aliases){
      if(kind==='criteria'&&!criterion && (db.vocab.objects[value]||value==='winter water')) continue;
      if(criterion && kind==='objects' && (db.vocab.criteria[value]||value==='WW'))continue;
      let at=0;
      while((at=s.indexOf(token,at))>=0){
        const start=at,end=at+token.length;at=end;
        if(mask.slice(start,end).some(Boolean))continue;
        if(/^[a-z0-9]/.test(token)&&/[a-z0-9]/.test(s[start-1]||''))continue;
        if(/[a-z0-9]$/.test(token)&&/[a-z0-9]/.test(s[end]||''))continue;
        const neg=s.slice(0,start).match(/(?:排除|不要|不含|不用|不使用|不包括|剔除|非|不采用|未使用|未采用|(?:^|\s)(?:-|without|exclude|not))\s*$/);
        if(neg && mask.slice(start-neg[0].length,start).every(v=>!v)){
          q.skip.push(value);mask.fill(true,start-neg[0].length,end);continue;
        }
        const geo=kind==='objects' && geos[value] && !opts.object;
        const field=geo?'region':kind,term=geo?geos[value]:value;
        if(!used.has(field+term)){q[field].push(term);used.add(field+term);}
        mask.fill(true,start,end);
      }
    }
    for(const [kind,v] of [['methods',opts.method],['objects',opts.object],['type',opts.type],['role',opts.role]]){
      if(v)q[kind]=kind==='type'&&v==='*'?[]:[v];
    }
    if(opts.region)q.region.push(opts.region);
    if(opts.role==='判据'&&opts.object&&db.vocab.criteria[opts.object]){
      q.criteria=unique([...q.criteria,opts.object]);q.objects=[];
    }
    if(q.criteria.length&&!q.role.includes('判据'))q.role.push('判据');
    const rest=s.split('').map((x,i)=>mask[i]?' ':x).join('')
      .replace(/请问|帮我|请帮忙|有没有|哪些|哪几篇|寻找|找出|搜索|检索|查询|研究了|研究|分析了|分析|数据|资料|文献|论文|使用了|使用|利用|用于|通过|观测了|观测|测量|计算|估算|获取|关于|基于|采用|给我|作者|文中|相关的|讨论|文章|怎么|如何|测定|找|用|的|里|了|在|与|和|及|或|有|中|是|请|[、，。,.?！？!：:()（）+]/g,' ')
      .replace(/\b(?:find|papers?|studies|that|in|the|a|of|an|on|using|used|to|measure|study|with|and|for)\b/g,' ');
    q.rest=unique(rest.split(/\s+/).filter(t=>t&&!['谁','过','剖面','有哪些','资料集'].includes(t)));
    if(!['methods','objects','region','criteria','ids','type','role','literals','skip'].some(k=>q[k].length)){
      q.literals=q.rest.length?q.rest:(s.trim()?[s.trim()]:[]);q.rest=[];
    }
    if(q.rest.length)q.warnings.push('“'+q.rest.join('、')+'”仅用于排序。加双引号可限定原文用词。');
    if(q.skip.length)q.warnings.push('排除条件只核对已收录的术语与海区，不能证明原文未使用某方法。');
    if(q.role.includes('判据')&&(q.methods.length||q.type.length))q.warnings.push('水团判据按论文筛选，不能据此判定该方法或关系用于水团识别。');
    if(/或者|或是|或|\bor\b/.test(s))q.warnings.push('多个已识别条件按同时满足处理。');
    return q;
  }
  const all=(arr,f)=>arr.every(f);
  function rank(p,q){
    if(q.ids.length&&!q.ids.includes(p.id))return;
    const {methods,objects,criteria}=p;
    const inSet=(xs,k)=>xs.some(v=>v.term===k);
    if(q.skip.some(k=>[methods,objects,criteria].some(xs=>inSet(xs,k))||p.regions.some(v=>v.includes(geos[k]||k))))return;
    if(!all(q.methods,k=>inSet(methods,k))||!all(q.objects,k=>inSet(objects,k))||!all(q.criteria,k=>inSet(criteria,k)))return;
    const loc=fold(p.regions);
    if(!all(q.region,k=>loc.includes(norm(k))||objects.some(o=>geos[o.term]===k)))return;
    if(!all(q.literals,k=>index(p).includes(k)))return;
    const m=methods.filter(x=>!q.methods.length||q.methods.includes(x.term));
    const o=objects.filter(x=>!q.objects.length||q.objects.includes(x.term));
    const w=criteria.filter(x=>!q.criteria.length||q.criteria.includes(x.term));
    if(!all(q.role,k=>k==='判据'?w.length:k==='核心对象'?o.some(x=>x.roles.includes(k)):m.some(x=>x.roles.includes(k))))return;
    const eligible=m.filter(x=>all(q.role.filter(k=>!['判据','核心对象'].includes(k)),k=>x.roles.includes(k)));
    const obj=o.filter(x=>!q.role.includes('核心对象')||x.roles.includes('核心对象'));
    const needM=q.methods.length||q.role.some(k=>!['判据','核心对象'].includes(k));
    const needO=q.objects.length||q.role.includes('核心对象');
    if((needM&&!eligible.length)||(needO&&!obj.length)||!all(q.methods,k=>inSet(eligible,k))||!all(q.objects,k=>inSet(obj,k)))return;
    const bound=needM||needO;
    const matches=tags=>all(q.type,k=>tags.some(z=>z.types.includes(k)));
    const ls=p.links.filter(l=>inSet(eligible,l.m)&&inSet(obj,l.o));
    const good=ls.filter(l=>linkOK(l,q.wide)&&matches(l.tags));
    const article=!bound && q.type.length && matches(p.article);
    if(q.type.length&&!article&&!good.length)return;
    const both=needM&&needO;
    const missingM=q.methods.filter(a=>!good.some(l=>l.m===a));
    const missingO=q.objects.filter(a=>!good.some(l=>l.o===a));
    if(q.type.length&&bound&&(missingM.length||missingO.length))return;
    const full=both&&good.length&&!missingM.length&&!missingO.length;
    const detail=ls.filter(l=>l.state==='待复核'||l.state==='间接关联'||l.state==='未证实');
    const hint=!both&&((needM&&eligible.every(v=>v.hintOnly&&!(q.wide&&v.expandable)))||(needO&&obj.every(v=>v.hintOnly&&!(q.wide&&v.expandable))));
    const tier=both?(full?0:1):Number(hint);
    const weight=l=>(l.state==='全文支持'?35:l.state==='直接关联'?22:l.state==='间接关联'?5:l.state==='待复核'?-6:0)+
      Math.min(6,l.tags.length*2)+(l.flags.length?-6:0);
    const byWeight=(a,b)=>weight(b)-weight(a);
    const links=(good.length?good:both?detail:[]).sort(byWeight);
    if(!bound&&!q.type.length)links.length=0;
    const primary=links[0];
    const focus=[...(needM?eligible:[]),...(needO?obj:[]),...(q.criteria.length||q.role.includes('判据')?w:[])];
    const title=norm(p.title);
    const points=(primary?weight(primary):0)+Math.min(good.length,3)+
        focus.reduce((u,x)=>u+(x.roles.includes('核心对象')?6:0)+(x.flags.length?-2:0)+(title.includes(norm(x.term))?3:0),0)+
        q.rest.filter(k=>index(p).includes(k)).length*4;
    let label=both?(full?primary.state:good.length?'仅部分配对':primary?.state||'仅同篇')
      :q.type.length?(good.length?'组合标签':'论文级线索'):q.role.includes('判据')?'水团判据':bound?'研究活动':'文献命中';
    if(q.criteria.length||q.role.includes('判据'))focus.sort((a,b)=>Number(b.roles.includes('判据'))-Number(a.roles.includes('判据')));
    if(hint)label='单词线索';if(full&&good.some(l=>l.broad))label='宽搜候选';
    return {p,tier,points,label,links,focus,article:article?p.article.filter(z=>z.types.some(t=>q.type.includes(t))):[]};
  }
  function search(query,options={}){
    const parsed=parse(query,options);parsed.wide=options.scope==="wide";
    const ranked=db.papers.map(p=>rank(p,parsed)).filter(Boolean);
    ranked.sort((a,b)=>a.tier-b.tier||b.points-a.points||Number(b.p.year||0)-Number(a.p.year||0)||b.p.id.localeCompare(a.p.id));
    return {parsed,main:ranked.filter(r=>!r.tier),more:ranked.filter(r=>r.tier)};
  }
  function support(row,q){
    const l=row.links[0];
    const tag=l?.tags.find(t=>t.types.some(k=>q.type.includes(k)));
    const selected=tag||row.article[0]||((q.role.length||!q.methods.length||!q.objects.length)&&row.focus[0])||l||row.focus[0];
    let ids=unique([...(selected?.proof||[]),...(l?.proof||[]),...row.focus.flatMap(x=>x.proof),
      ...row.links.flatMap(x=>[...x.proof,...x.tags.flatMap(t=>t.proof)]),...row.article.flatMap(t=>t.proof)]);
    if(!ids.length && q.literals.length)ids=row.p.proof.map((e,j)=>j).filter(j=>q.literals.some(v=>norm(row.p.proof[j][1]).includes(v)));
    if(!selected && !ids.length && q.ids.length)ids=row.p.proof.slice(0,2).map((e,j)=>j);
    const pair=l?l.m+' × '+l.o:'';
    const display=selected===l||selected===tag?pair:selected?.term||'';
    return {ids,display,why:selected?.why||'',origin:selected?.origin||selected?.source||'',
      types:unique([...(l?.tags||[]),...row.article].flatMap(t=>t.types))};
  }
  function selection(result){
    return result.main.map(row=>({id:row.p.id,proof:support(row,result.parsed).ids.slice(0,2)}))
      .filter(x=>x.proof.length).slice(0,10);
  }
  return {parse,search,types,roles,norm,support,selection};
}
module.exports = createSearch;
