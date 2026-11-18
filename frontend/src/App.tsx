import {FormEvent,useCallback,useEffect,useRef,useState} from 'react';
import type {ReactNode} from 'react';
import {
  MessageSquare, Plus, Trash2, Edit3, Copy, Check, Send, Square, Calendar,
  Bell, Settings, User, LogOut, X, ExternalLink, ShieldCheck, AlertTriangle,
  AlertCircle, Info, Sparkles, RefreshCw, FileText, Download, Upload, Search,
  Eye, EyeOff, Clock, ArrowRight, CheckCircle2, Layers, PanelLeft, BookOpen,
  Mail, Key, ArrowLeft, Zap, BarChart3, Users, Lock, LockOpen, ThumbsUp, ThumbsDown
} from 'lucide-react';

type Trace={request_id:string;call_id:string;name:string;description?:string;input_schema?:unknown;output_schema?:unknown;arguments:unknown;output?:any;error?:unknown;duration_ms?:number|null};
type ResultBlock={tool_call_id:string;tool_name:string;status:string;data?:unknown;assumptions:string[];warnings:string[];missing_data:string[];provenance:string[]};
type AnswerSection={title:string;content:string;items:string[];evidence_tool_call_ids?:string[]};
type PresentationStatus='VERIFIED'|'PARTIAL'|'UNKNOWN'|'NEEDS_INPUT'|'FAILED';
type PresentationBase={block_id:string;title:string;description?:string|null;status:PresentationStatus;evidence_tool_call_ids:string[]};
type MetricItem={label:string;value:string;detail?:string|null;emphasis:boolean};
type KeyValueItem={label:string;value:string;status?:string|null};
type TableColumn={key:string;label:string;align:'left'|'center'|'right'};
type TableRow={values:Record<string,string>;status?:string|null;emphasis:boolean};
type ChecklistItem={label:string;detail?:string|null;state:'DONE'|'PENDING'|'WARNING'|'UNKNOWN'|'INFO'};
type TimelineItem={title:string;date?:string|null;time?:string|null;detail?:string|null;meta:string[]};
type CatalogItem={item_id:string;title:string;kind:'FORM'|'DOCUMENT';group:string;source_url:string};
type CatalogPage={groups:{key:string;label:string;count:number}[];group:string|null;query:string;total_entries:number;total:number;page:number;page_size:number;pages:number;items:CatalogItem[]};
type CatalogDetail=CatalogItem&{images:{url:string;pdf_page:number;role:string}[]};
type PresentationBlock=
 | (PresentationBase&{type:'metrics';metrics:MetricItem[]})
 | (PresentationBase&{type:'table';columns:TableColumn[];rows:TableRow[]})
 | (PresentationBase&{type:'catalog';catalog:CatalogPage})
 | (PresentationBase&{type:'source_table';table_id:string;source_url:string;images:{url:string;pdf_page:number;role:'TABLE_AND_CAPTION'|'LINKED_CONTEXT'|'LINKED_NOTES'}[]})
 | (PresentationBase&{type:'key_value';items:KeyValueItem[]})
 | (PresentationBase&{type:'checklist';items:ChecklistItem[]})
 | (PresentationBase&{type:'timeline';events:TimelineItem[]})
 | (PresentationBase&{type:'notice';tone:'info'|'warning'|'error';content:string;items:string[]});
type StepMemory={step_id:string;tool:string;depends_on:string[];state:string;outcome:'usable'|'empty'|'param_error'|'errored';attempts:number;trace_call_ids:string[];fallback_used:boolean};
type Verification={status:'VERIFIED'|'PARTIAL'|'FAILED';can_finalize:boolean;usable_steps:string[];unusable_steps:string[];missing_data:string[];issues:string[]};
type AdvisorCitation={chunk_id:string;document_id:string;document_version_id:number;document_title:string;section?:string|null;page?:number|null;excerpt:string;source_url:string;form_url?:string|null;effective_from?:string|null;verification_status:'VERIFIED'|'NEEDS_REVIEW'|'REVOKED';retrieval_scores?:Record<string,number|null>};
type Reply={status:string;intent:string;summary:string;request_id:string;session_id:string;sections:AnswerSection[];presentation_blocks?:PresentationBlock[];citations?:AdvisorCitation[];missing_inputs:string[];evidence_tool_call_ids:string[];result_blocks:ResultBlock[];tool_calls:Trace[];execution_plan?:Record<string,unknown>[];working_memory?:Record<string,StepMemory>;execution_rounds?:string[][];verification?:Verification|null};
type Chat={id:string;question:string;sequence?:number;answer?:Reply;error?:string};
type SessionSummary={session_id:string;title:string;message_count:number;updated_at:string;summary_model_consent?:boolean;profile_consent?:boolean|null};
type SessionState={session_id:string;title:string;history:{role:string;content:any}[];summary_model_consent?:boolean;profile_consent?:boolean|null};
type AccountProfile={profile:{cohort:string|null;program:string|null;study_mode:string|null;year:string|null};has_profile:boolean;summary:string};
type SearchSnippet={text:string;ranges:[number,number][]};
type SearchHit={session_id:string;title:string;updated_at:string;message_count:number;title_match:boolean;match_count:number;matches:{sequence:number;role:string;snippet:SearchSnippet}[]};
type UsageSummary={tier?:'hnue'|'external'|'admin';limit:number|null;window_hours:number;used:number;remaining:number|null;unlimited:boolean;percent_remaining:number|null;next_slot_at:string|null;window_clear_at:string|null;now:string};
type UsageDay={day:string;new_users:number;total_users:number;turns:number;active_users:number;input_tokens:number;output_tokens:number};
type UsageOverview={budget?:{limit_usd:number|null;spent_today_usd:number|null;resets_at:string;exhausted:boolean};days:number;generated_at:string;users:{total:number;active:number;admins:number;active_7d:number;active_30d:number;new_in_window:number};turns:{in_window:number;all_time:number;by_status:Record<string,number>;median_duration_ms:number|null};tokens:{window_input:number;window_output:number;window_total:number;all_time_input:number;all_time_output:number;window_cost_usd:number|null;all_time_cost_usd:number|null;price_configured:boolean;by_model:Record<string,{calls:number;input_tokens:number;output_tokens:number;total_tokens:number}>};by_day:UsageDay[]};
type UsageUserRow={user_id:number;username:string;full_name:string|null;student_id:string|null;role:string;account_type?:'hnue'|'external';joined_at:string;turns:number;input_tokens:number;output_tokens:number;total_tokens:number;cost_usd:number|null;last_turn_at:string|null};
type InspectTarget={question:string;reply:Reply};
type ProfileField={key:string;label:string;type:'text'|'date'|'tel';max_length:number;sensitive:boolean;description:string};
type PortalUser={form_profile:Record<string,string>;id:number;username:string;full_name:string|null;email:string|null;student_id:string|null;program:string;google_connected:boolean;account_type?:'hnue'|'external';role:'ADMIN'|'USER';is_active:boolean;created_at:string;updated_at:string};
type GoogleAuthConfig={enabled:boolean;client_id:string;quota?:{hnue:number;external:number;window_hours:number}};
type GoogleCredentialResponse={credential:string};
type PortalNotice={id:number;external_id:string;category:string|null;title:string;summary:string;source_url:string;links:string[];label:string|null;highlights:string[];highlight_mode:string;published_at:string};
type Recipient={id:number;email:string;student_id:string;is_active:boolean;owner?:string|null;created_at:string};
type CrawlRun={id:number;status:string;fetched_count:number;inserted_count:number;queued_email_count:number;sent_email_count:number;error_message?:string|null;started_at:string;finished_at?:string|null};
type ScheduleEntry={id?:number;course_name:string;course_code:string;class_code:string|null;room:string|null;instructor:string|null;instructor_email:string|null;date:string;start_time:string;end_time:string;period_start:number|null;period_end:number|null;source:'PASTE'|'IMAGE'|'MANUAL';starts_at?:string;ends_at?:string};
type ApiResult<T>={status:string;data:T;warnings:string[];missing_data:string[]};

declare global {
 interface Window {
  google?:{accounts:{id:{initialize:(options:{client_id:string;callback:(response:GoogleCredentialResponse)=>void})=>void;renderButton:(element:HTMLElement,options:Record<string,string|number>)=>void}}};
 }
}

const post=(body:unknown):RequestInit=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const HTTP_MESSAGES:Record<number,string>={400:'Yêu cầu không hợp lệ.',401:'Phiên đăng nhập đã hết hạn. Hãy đăng nhập lại.',403:'Bạn không có quyền thực hiện thao tác này.',404:'Không tìm thấy dữ liệu được yêu cầu.',409:'Dữ liệu đã thay đổi ở nơi khác. Hãy tải lại rồi thử lại.',413:'Tệp hoặc nội dung gửi lên quá lớn.',422:'Nội dung gửi lên không hợp lệ.',429:'Bạn gửi quá nhiều yêu cầu. Hãy đợi một lát rồi thử lại.',502:'Máy chủ cố vấn tạm thời không phản hồi. Hãy thử lại sau ít phút.',503:'Dịch vụ đang bận hoặc tạm dừng. Hãy thử lại sau ít phút.',504:'Máy chủ xử lý quá lâu. Hãy thử lại.'};
function httpErrorMessage(status:number,detail:unknown):string{
 if(typeof detail==='string'&&detail.trim())return detail;
 if(Array.isArray(detail)){const first=detail[0];const msg=first&&typeof first==='object'&&'msg' in first?String((first as{msg:unknown}).msg):'';if(msg)return `Dữ liệu không hợp lệ: ${msg}`}
 return HTTP_MESSAGES[status]||(status>=500?`Máy chủ gặp lỗi (mã ${status}). Hãy thử lại sau.`:`Yêu cầu không thực hiện được (mã ${status}).`);
}
/** One fetch path for every API call: Bearer, Vietnamese network/HTTP errors and the 401 session-expired event. */
async function apiResponse(path:string,token:string,init?:RequestInit):Promise<Response>{
 const headers=new Headers(init?.headers);if(init?.body&&!headers.has('Content-Type')&&!(init.body instanceof FormData))headers.set('Content-Type','application/json');if(token)headers.set('Authorization',`Bearer ${token}`);
 let r:Response;
 try{r=await fetch(`/api${path}`,{...init,headers})}
 catch(e){if(e instanceof DOMException&&e.name==='AbortError')throw e;throw new Error('Không kết nối được máy chủ. Hãy kiểm tra mạng hoặc trạng thái ứng dụng rồi thử lại.')}
 if(!r.ok){const b=await r.json().catch(()=>({}));if(r.status===401&&!path.startsWith('/auth/'))window.dispatchEvent(new Event('hnue-auth-expired'));throw new Error(httpErrorMessage(r.status,(b as{detail?:unknown}).detail))}
 return r;
}
async function portalApi<T>(path:string,token:string,init?:RequestInit):Promise<T>{
 const r=await apiResponse(path,token,init);
 if(r.status===204)return undefined as T;
 return r.json().catch(()=>{throw new Error('Máy chủ trả về dữ liệu không đọc được. Hãy thử lại.')});
}
async function api<T>(path:string,init?:RequestInit):Promise<T>{return portalApi<T>(path,sessionStorage.getItem('hnue-app-token')||'',init)}
const show=(v:unknown)=>v===null||v===undefined||v===''?'—':String(v);
const makeSessionId=()=>`local_${crypto.randomUUID().replaceAll('-','').slice(0,16)}`;

/* --- Demo Constants for Immediate UI/UX Exploration --- */
function useEscapeClose(close:()=>void){
 useEffect(()=>{const escape=(event:KeyboardEvent)=>{if(event.key==='Escape')close()};document.addEventListener('keydown',escape);return()=>document.removeEventListener('keydown',escape)},[close]);
}

type ServiceStatus={document_search_available:boolean;ai_budget_exhausted:boolean;ai_budget_resets_at:string|null};
function useServiceStatus(){
 const [status,setStatus]=useState<ServiceStatus|null>(null);
 useEffect(()=>{let alive=true;const load=()=>{portalApi<ServiceStatus>('/status','').then(value=>{if(alive)setStatus(value)}).catch(()=>{/* the notice is optional */})};load();const timer=setInterval(load,60000);return()=>{alive=false;clearInterval(timer)}},[]);
 return status;
}
function ServiceNotice({status}:{status:ServiceStatus|null}){
 if(!status)return null;
 const text=status.ai_budget_exhausted?'Hôm nay app đã dùng hết ngân sách AI. Bạn quay lại vào ngày mai nhé.':!status.document_search_available?'Tra cứu tài liệu đang tạm dừng. Câu hỏi về quy chế, quy định và biểu mẫu có thể chưa trả lời được. Lượt hỏi bị lỗi sẽ không bị trừ.':'';
 return text?<p className="service-notice" role="status" data-testid="service-notice"><AlertTriangle size={14} aria-hidden="true"/><span>{text}</span></p>:null;
}

const PENDING_QUESTION_KEY='hnue-pending-question';
function readPendingQuestion(){try{return sessionStorage.getItem(PENDING_QUESTION_KEY)||''}catch{return ''}}
function clearPendingQuestion(){try{sessionStorage.removeItem(PENDING_QUESTION_KEY)}catch{/* storage unavailable */}}
const GUEST_SUGGESTIONS=[
 {icon:FileText,label:'Tìm biểu mẫu sinh viên',text:'Tìm giúp mình mẫu đơn xin xác nhận sinh viên'},
 {icon:BookOpen,label:'Miễn giảm học phí',text:'Quy định và thủ tục miễn giảm học phí như thế nào?'},
 {icon:ShieldCheck,label:'Học phần GDQPAN',text:'Cho mình biết các học phần Giáo dục Quốc phòng - An ninh'},
];

export default function App(){
 const [token,setToken]=useState(()=>sessionStorage.getItem('hnue-app-token')||'');
 const [user,setUser]=useState<PortalUser|null>(null);
 const [checking,setChecking]=useState(true);
 const [signInOpen,setSignInOpen]=useState(false);
 // A token just issued by sign-in needs no /auth/me round trip (it would also remount the chat).
 const issuedToken=useRef('');

 useEffect(()=>{document.documentElement.setAttribute('data-theme','dark')},[]);

 useEffect(()=>{
  const expired=()=>{sessionStorage.removeItem('hnue-app-token');setToken('');setUser(null);setSignInOpen(true)};
  window.addEventListener('hnue-auth-expired',expired);
  return()=>window.removeEventListener('hnue-auth-expired',expired);
 },[]);

 useEffect(()=>{
  if(!token){setChecking(false);setUser(null);return}
  if(token===issuedToken.current)return;
  setChecking(true);
  portalApi<PortalUser>('/auth/me',token)
   .then(setUser)
   .catch(()=>{sessionStorage.removeItem('hnue-app-token');setToken('');setUser(null)})
   .finally(()=>setChecking(false));
 },[token]);

 const authenticated=useCallback((nextToken:string,nextUser:PortalUser)=>{
  sessionStorage.setItem('hnue-app-token',nextToken);
  issuedToken.current=nextToken;
  setToken(nextToken);setUser(nextUser);setSignInOpen(false);setChecking(false);
 },[]);

 async function logout(){
  try{if(token)await portalApi('/auth/logout',token,{method:'POST'})}catch{/* the local session is cleared anyway */}
  sessionStorage.removeItem('hnue-app-token');
  setToken('');setUser(null);
 }

 if(checking)return <div className="auth-loading" role="status"><p>Đang mở không gian học tập…</p></div>;
 if(!user)return <>
  <GuestHome onSignIn={()=>setSignInOpen(true)}/>
  {signInOpen&&<SignInDialog onAuthenticated={authenticated} close={()=>setSignInOpen(false)}/>}
 </>;
 return <AdvisorApp key={user.id} token={token} user={user} onUserChange={setUser} onLogout={logout}/>;
}

/** Signed-out home: the chat shell without history, like the public start page of ChatGPT/Gemini.
 * Sending (or the sign-in buttons) opens the sign-in dialog; the typed question waits in sessionStorage
 * and is placed in a new chat after sign-in, never sent automatically. */
function GuestHome({onSignIn}:{onSignIn:()=>void}){
 const [question,setQuestion]=useState(readPendingQuestion);
 const [sidebarOpen,setSidebarOpen]=useState(false);
 const serviceStatus=useServiceStatus();
 const input=useRef<HTMLTextAreaElement>(null);
 useEffect(()=>{const el=input.current;if(!el)return;el.style.height='auto';el.style.height=`${el.scrollHeight}px`},[question]);
 function ask(event?:FormEvent){
  event?.preventDefault();
  const value=question.trim();
  try{if(value)sessionStorage.setItem(PENDING_QUESTION_KEY,value);else sessionStorage.removeItem(PENDING_QUESTION_KEY)}catch{/* storage unavailable */}
  onSignIn();
 }
 function suggest(text:string){setQuestion(text);input.current?.focus()}
 return <div className={`app advisor-ui guest-home ${sidebarOpen?'sidebar-open':''}`}>
  <aside className="app-sidebar" id="guest-sidebar">
   <div className="sidebar-brand">
    <div className="sidebar-brand-crest-wrap">
     <img src="/assets/logo-hnue.png" alt="HNUE Logo" className="sidebar-brand-crest"/>
     <div className="sidebar-crest-glow" aria-hidden="true"/>
    </div>
    <div className="sidebar-brand-text"><b>HNUE Advisor</b><small>Cố vấn học tập AI 2026</small></div>
   </div>
   <button type="button" className="guest-new-chat" data-testid="guest-new-chat-btn" onClick={()=>{setSidebarOpen(false);setQuestion('');input.current?.focus()}}>
    <Plus size={16} aria-hidden="true"/><span>Chat mới</span>
   </button>
   <p className="guest-sidebar-hint"><Info size={15} aria-hidden="true"/><span><button type="button" onClick={onSignIn}>Đăng nhập</button> để lưu lịch sử trò chuyện</span></p>
   <button type="button" className="guest-signin-primary" data-testid="guest-sidebar-signin-btn" onClick={onSignIn}>Đăng nhập</button>
  </aside>

  <section className="app-frame">
   <header className="app-topbar">
    <div className="topbar-title">
     <button className="sidebar-toggle" type="button" aria-label="Mở thanh bên" aria-expanded={sidebarOpen} aria-controls="guest-sidebar" onClick={()=>setSidebarOpen(value=>!value)}>
      <PanelLeft size={18} aria-hidden="true"/>
     </button>
     <div className="topbar-brand-group">
      <img src="/assets/logo-hnue.png" alt="HNUE" className="topbar-crest-mini"/>
      <div><h1>HNUE Advisor</h1><span>Cố vấn học tập AI 2026</span></div>
     </div>
    </div>
    <div className="topbar-meta">
     <button type="button" className="guest-topbar-signin" data-testid="guest-topbar-signin-btn" onClick={onSignIn}>Đăng nhập</button>
    </div>
   </header>

   <main className="guest-stage">
    <h2 className="guest-greeting"><span>Xin chào, mình là Cố vấn HNUE.</span> Bắt đầu từ đâu nhé?</h2>
    <ServiceNotice status={serviceStatus}/>
    <form className="composer guest-composer" onSubmit={ask}>
     <textarea ref={input} aria-label="Câu hỏi cho cố vấn" data-testid="guest-composer-textarea" rows={1} autoFocus value={question} placeholder="Hỏi cố vấn về quy chế, học phí, lịch học, biểu mẫu…"
      onChange={event=>setQuestion(event.target.value)}
      onKeyDown={event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.nativeEvent.isComposing){event.preventDefault();ask()}}}/>
     <div className="composer-actions">
      <button aria-label="Gửi câu hỏi" data-testid="guest-send-btn" disabled={!question.trim()}><Send size={18} aria-hidden="true"/></button>
     </div>
    </form>
    <div className="guest-suggestions">
     {GUEST_SUGGESTIONS.map(({icon:Icon,label,text})=><button type="button" key={label} onClick={()=>suggest(text)}>
      <Icon size={15} aria-hidden="true"/><span>{label}</span>
     </button>)}
    </div>
   </main>
   <p className="guest-footnote">Cố vấn AI có thể chưa chính xác. Hãy đối chiếu văn bản chính thức của Trường Đại học Sư phạm Hà Nội.</p>
  </section>
  {sidebarOpen&&<button className="backdrop sidebar-backdrop" aria-label="Đóng thanh bên" onClick={()=>setSidebarOpen(false)}/>}
 </div>;
}

function SignInDialog({onAuthenticated,close}:{onAuthenticated:(token:string,user:PortalUser)=>void;close:()=>void}){
 const [mode,setMode]=useState<'choose'|'login'|'register'>('choose');
 const [identifier,setIdentifier]=useState(''),[fullName,setFullName]=useState(''),[username,setUsername]=useState(''),[email,setEmail]=useState(''),[password,setPassword]=useState(''),[confirmPassword,setConfirmPassword]=useState('');
 const [showPassword,setShowPassword]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const [googleConfig,setGoogleConfig]=useState<GoogleAuthConfig|null>(null);
 useEscapeClose(close);
 useEffect(()=>{portalApi<GoogleAuthConfig>('/auth/google/config','').then(setGoogleConfig).catch(()=>setGoogleConfig({enabled:false,client_id:''}))},[]);
 const emailValid=/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email.trim());
 const usernameValid=/^[a-zA-Z0-9._-]{3,30}$/.test(username.trim());
 // Without a Google client the password form is the only way in, so it opens directly.
 const passwordMode=mode==='choose'&&googleConfig&&!googleConfig.enabled?'login':mode;
 function switchMode(next:'choose'|'login'|'register'){setMode(next);setError('');setPassword('');setConfirmPassword('')}
 async function submit(event:FormEvent){
  event.preventDefault();setError('');
  if(passwordMode==='register'){
   if(fullName.trim().length<2){setError('Họ và tên cần ít nhất 2 ký tự');return}
   if(!usernameValid){setError('Tên đăng nhập cần 3–30 ký tự, chỉ gồm chữ, số, dấu chấm, gạch dưới hoặc gạch ngang');return}
   if(!emailValid){setError('Email chưa đúng định dạng, ví dụ ten@gmail.com');return}
   if(password.length<10){setError('Mật khẩu cần ít nhất 10 ký tự');return}
   if(password!==confirmPassword){setError('Mật khẩu nhập lại chưa khớp');return}
  }
  setBusy(true);
  try{
   const result=await portalApi<{token:string;user:PortalUser}>(passwordMode==='login'?'/auth/login':'/auth/register','',post(passwordMode==='login'?{username:identifier,password}:{full_name:fullName,username,email,password}));
   onAuthenticated(result.token,result.user);
  }catch(e){setError(e instanceof Error?e.message:'Không thể xác thực tài khoản')}
  finally{setBusy(false)}
 }
 const quota=googleConfig?.quota;
 return <div className="signin-layer advisor-ui">
  <button className="backdrop" aria-label="Đóng hộp đăng nhập" onClick={close}/>
  <section className="signin-dialog" role="dialog" aria-modal="true" aria-labelledby="signin-title" data-testid="signin-dialog">
   <button type="button" className="signin-close" aria-label="Đóng" onClick={close}><X size={18} aria-hidden="true"/></button>
   <img src="/assets/logo-hnue.png" alt="" className="signin-crest"/>
   <h2 id="signin-title">{passwordMode==='register'?'Tạo tài khoản':'Đăng nhập HNUE Advisor'}</h2>
   <p className="signin-lead">Lưu lịch sử trò chuyện, lịch học và thông báo đào tạo của bạn.</p>
   {passwordMode==='choose'?<>
    {googleConfig&&<GoogleAuthButton clientId={googleConfig.client_id} enabled={googleConfig.enabled} mode="login" onAuthenticated={onAuthenticated} onError={setError}/>}
    {quota&&<ul className="signin-quota" data-testid="signin-quota">
     <li><b>Google trường @hnue.edu.vn</b><span>{quota.hnue} lượt hỏi / {quota.window_hours} giờ</span></li>
     <li><b>Google khác hoặc đăng ký bằng mật khẩu</b><span>{quota.external} lượt hỏi / {quota.window_hours} giờ</span></li>
    </ul>}
    {error&&<div className="auth-error" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span></div>}
    <button type="button" className="signin-link" data-testid="signin-password-link" onClick={()=>switchMode('login')}>Đăng nhập bằng tên đăng nhập và mật khẩu</button>
   </>:<form className="auth-form" onSubmit={submit}>
    {passwordMode==='register'&&<>
     <label>Họ và tên<input autoFocus data-testid="auth-fullname-input" value={fullName} onChange={e=>setFullName(e.target.value)} placeholder="Nguyễn Văn An" autoComplete="name"/></label>
     <label>Tên đăng nhập<input data-testid="auth-username-input" value={username} onChange={e=>setUsername(e.target.value)} placeholder="nguyenvanan" autoComplete="username"/><small className={username&&!usernameValid?'invalid':''}>3–30 ký tự: chữ, số, dấu chấm, _ hoặc -.</small></label>
     <label>Email<input data-testid="auth-email-input" type="email" value={email} onChange={e=>setEmail(e.target.value)} placeholder="ten@gmail.com" autoComplete="email"/><small className={email&&!emailValid?'invalid':''}>Email không được xác minh.</small></label>
    </>}
    {passwordMode==='login'&&<label>Email hoặc tên đăng nhập<input autoFocus data-testid="auth-identifier-input" value={identifier} onChange={e=>setIdentifier(e.target.value)} placeholder="stu900000044@hnue.edu.vn hoặc nguyenvanan" autoComplete="username"/></label>}
    {passwordMode==='register'&&quota&&<p className="signin-register-note" data-testid="signin-register-note">Tài khoản đăng ký bằng mật khẩu có {quota.external} lượt hỏi / {quota.window_hours} giờ. Sinh viên HNUE đăng nhập bằng Google trường để có {quota.hnue} lượt.</p>}
    <label>Mật khẩu
     <div className="password-field">
      <input data-testid="auth-password-input" type={showPassword?'text':'password'} value={password} onChange={e=>setPassword(e.target.value)} placeholder={passwordMode==='register'?'Tối thiểu 10 ký tự':'Nhập mật khẩu'} autoComplete={passwordMode==='login'?'current-password':'new-password'}/>
      <button type="button" aria-label={showPassword?'Ẩn mật khẩu':'Hiện mật khẩu'} onClick={()=>setShowPassword(value=>!value)}>{showPassword?<EyeOff size={16} aria-hidden="true"/>:<Eye size={16} aria-hidden="true"/>}</button>
     </div>
    </label>
    {passwordMode==='register'&&<label>Nhập lại mật khẩu
     <div className="password-field"><input data-testid="auth-confirm-password-input" type={showPassword?'text':'password'} value={confirmPassword} onChange={e=>setConfirmPassword(e.target.value)} placeholder="Nhập lại mật khẩu" autoComplete="new-password"/></div>
    </label>}
    {error&&<div className="auth-error" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span></div>}
    <button className="auth-submit" data-testid="auth-submit-btn" disabled={busy||(passwordMode==='login'?(!identifier.trim()||!password):(!fullName.trim()||!username.trim()||!email.trim()||!password||!confirmPassword))}>
     {busy?<Sparkles size={16} className="spin" aria-hidden="true"/>:<ArrowRight size={16} aria-hidden="true"/>}
     <span>{passwordMode==='login'?'Đăng nhập':'Tạo tài khoản'}</span>
    </button>
    <p className="signin-switch">{passwordMode==='login'?<>Chưa có tài khoản? <button type="button" onClick={()=>switchMode('register')}>Đăng ký tài khoản</button></>:<>Đã có tài khoản? <button type="button" onClick={()=>switchMode('login')}>Đăng nhập</button></>}</p>
    {googleConfig?.enabled&&<button type="button" className="signin-link" onClick={()=>switchMode('choose')}><ArrowLeft size={14} aria-hidden="true"/><span>Đăng nhập bằng Google</span></button>}
   </form>}
  </section>
 </div>;
}

function GoogleAuthButton({clientId,enabled,mode,onAuthenticated,onError}:{clientId:string;enabled:boolean;mode:'login'|'register';onAuthenticated:(token:string,user:PortalUser)=>void;onError:(message:string)=>void}){
 const slot=useRef<HTMLDivElement>(null),[loading,setLoading]=useState(false);
 useEffect(()=>{
  if(!enabled||!clientId||!slot.current)return;
  let cancelled=false;
  const render=()=>{
   if(cancelled||!slot.current||!window.google)return;
   slot.current.replaceChildren();
   window.google.accounts.id.initialize({
    client_id:clientId,
    callback:async response=>{
     setLoading(true);
     onError('');
     try{
      const result=await portalApi<{token:string;user:PortalUser}>('/auth/google','',post({credential:response.credential}));
      onAuthenticated(result.token,result.user);
     }catch(error){
      onError(error instanceof Error?error.message:'Không thể xác thực với Google');
      setLoading(false);
     }
    },
   });
   window.google.accounts.id.renderButton(slot.current,{type:'standard',theme:'outline',size:'large',text:mode==='login'?'signin_with':'signup_with',shape:'pill',logo_alignment:'left',locale:'vi',width:360});
  };
  const existing=document.querySelector<HTMLScriptElement>('script[data-google-identity]');
  if(window.google)render();
  else if(existing)existing.addEventListener('load',render,{once:true});
  else{const script=document.createElement('script');script.src='https://accounts.google.com/gsi/client?hl=vi';script.async=true;script.defer=true;script.dataset.googleIdentity='true';script.addEventListener('load',render,{once:true});script.addEventListener('error',()=>onError('Không tải được đăng nhập Google. Hãy kiểm tra kết nối mạng.'),{once:true});document.head.appendChild(script)}
  return()=>{cancelled=true;existing?.removeEventListener('load',render)};
 },[clientId,enabled,mode,onAuthenticated,onError]);
 if(!enabled)return <p className="google-config-note">Đăng nhập Google sẽ xuất hiện sau khi cấu hình OAuth Client ID.</p>;
 return <div className="google-auth-area">{loading&&<span className="google-auth-status" role="status">Đang đăng nhập…</span>}<div ref={slot} className={loading?'google-button-slot is-loading':'google-button-slot'}/></div>;
}

function SettingsCenter({token,user,usage,onUserChange,onLogout,close}:{token:string;user:PortalUser;usage:UsageSummary|null;onUserChange:(user:PortalUser)=>void;onLogout:()=>void;close:()=>void}){
 const [fullName,setFullName]=useState(user.full_name||''),[username,setUsername]=useState(user.username),[email,setEmail]=useState(user.email||''),[program]=useState(user.program||'');
 const [formProfile,setFormProfile]=useState<Record<string,string>>(user.form_profile||{}),[profileFields,setProfileFields]=useState<ProfileField[]>([]);
 const [currentPassword,setCurrentPassword]=useState(''),[newPassword,setNewPassword]=useState(''),[confirmPassword,setConfirmPassword]=useState('');
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[success,setSuccess]=useState('');
 useEscapeClose(close);
 useEffect(()=>{const controller=new AbortController();portalApi<{fields:ProfileField[]}>('/auth/profile-fields',token,{signal:controller.signal}).then(result=>setProfileFields(result.fields)).catch(()=>{if(!controller.signal.aborted)setError('Chưa tải được các trường hồ sơ bổ sung. Hãy đóng và mở lại Cài đặt.')});return()=>controller.abort()},[token]);
 function profileInputs(sensitive:boolean){return profileFields.filter(field=>field.sensitive===sensitive).map(field=><label key={field.key}>{field.label}<input type={field.type} aria-label={field.label} title={field.description} maxLength={field.max_length} value={formProfile[field.key]||''} disabled={busy} onChange={event=>setFormProfile(current=>({...current,[field.key]:event.target.value}))}/></label>)}
 async function saveProfile(event:FormEvent){event.preventDefault();setBusy(true);setError('');setSuccess('');try{const updated=await portalApi<PortalUser>('/auth/profile',token,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({full_name:fullName,username,email,program,form_profile:formProfile})});onUserChange(updated);setUsername(updated.username);setFormProfile(updated.form_profile||{});setSuccess('Đã cập nhật hồ sơ của bạn.')}catch(e){setError(e instanceof Error?e.message:'Không thể cập nhật hồ sơ')}finally{setBusy(false)}}
 async function changePassword(event:FormEvent){event.preventDefault();setError('');setSuccess('');if(newPassword!==confirmPassword){setError('Mật khẩu mới nhập lại chưa khớp');return}setBusy(true);try{await portalApi('/auth/change-password',token,post({current_password:currentPassword,new_password:newPassword}));setCurrentPassword('');setNewPassword('');setConfirmPassword('');setSuccess('Đã đổi mật khẩu thành công.')}catch(e){setError(e instanceof Error?e.message:'Không thể đổi mật khẩu')}finally{setBusy(false)}}
 return <aside className="drawer settings-center" role="dialog" aria-modal="true" aria-labelledby="settings-title">
  <div className="drawer-head settings-head">
   <div><small>TÀI KHOẢN CỦA BẠN</small><h2 id="settings-title">Hồ sơ & cài đặt</h2></div>
   <button aria-label="Đóng cài đặt" data-testid="settings-close-btn" onClick={close}><X size={18} aria-hidden="true"/></button>
  </div>
  <div className="drawer-content settings-body">
   <section className="profile-hero">
    <span>{(user.full_name||user.username).slice(0,1).toUpperCase()}</span>
    <div>
     <h3>{user.full_name||'Chưa cập nhật họ tên'}</h3>
     <p>{user.email||user.username}</p>
     <small>{user.role==='ADMIN'?'Quản trị viên':'Sinh viên'} · Tham gia {new Date(user.created_at).toLocaleDateString('vi-VN')}</small>
    </div>
   </section>
   {(error||success)&&<div className={error?'settings-message error-message':'settings-message success-message'} role="alert">
    {error?<AlertCircle size={15} aria-hidden="true"/>:<CheckCircle2 size={15} aria-hidden="true"/>}
    <span>{error||success}</span>
   </div>}
   <section className="settings-section usage-section" data-testid="settings-usage-section">
    <div className="settings-section-title">
     <div><h3>Mức sử dụng còn lại</h3><p>Mỗi tài khoản có {usage?.unlimited?'số lượt không giới hạn':`${usage?.limit??'…'} lượt hỏi trong ${usage?.window_hours??24} giờ gần nhất`}; mỗi câu gửi đi, kể cả Tạo lại và Thử lại, tính một lượt.</p></div>
    </div>
    <UsageMeterCard usage={usage}/>
   </section>
   <section className="settings-section">
    <div className="settings-section-title">
     <div><h3>Thông tin cá nhân</h3><p>Thông tin này được dùng để cá nhân hóa không gian học tập.</p></div>
    </div>
    <form className="settings-form" onSubmit={saveProfile}>
     <label>Họ và tên<input data-testid="settings-fullname-input" value={fullName} onChange={e=>setFullName(e.target.value)}/></label>
     <label>Tên đăng nhập<input data-testid="settings-username-input" value={username} onChange={e=>setUsername(e.target.value)} autoComplete="username"/><small>3–30 ký tự: chữ, số, dấu chấm, _ hoặc -.</small></label>
     <label>{user.google_connected?'Email Google':'Email'}<input data-testid="settings-email-input" value={email} readOnly={user.google_connected} onChange={e=>setEmail(e.target.value)} autoComplete="email"/>{user.google_connected&&<small>Email đăng nhập Google, không đổi được.</small>}</label>
     <label>Chương trình đào tạo<input value={program} readOnly aria-readonly="true"/></label>
     <div className="profile-facts">
      <span><b>Mã sinh viên</b>{user.student_id||'—'}</span>
      <span><b>Vai trò</b>{user.role==='ADMIN'?'Admin':'User'}</span>
      <span><b>Tài khoản Google</b>{user.google_connected?'Đã liên kết':'Chưa liên kết'}</span>
     </div>
     <fieldset className="profile-extra-fields">
      <legend>Thông tin bổ sung</legend>
      <p>Tất cả đều tùy chọn. Chỉ nhập thông tin của bạn; xóa nội dung rồi lưu để gỡ khỏi hồ sơ. Khóa học, ngành học và hình thức đào tạo có thể được cố vấn dùng trong chat sau khi bạn đồng ý cho từng cuộc trò chuyện.</p>
      {profileInputs(false)}
     </fieldset>
     <details className="profile-sensitive-fields">
      <summary>Giấy tờ tùy thân · tùy chọn</summary>
      <p>Chỉ lưu nếu bạn muốn bổ sung vào hồ sơ. Hồ sơ lưu trên máy chủ ứng dụng. Thông tin gõ trực tiếp trong chat vẫn được gửi cho Gemini và lưu lịch sử.</p>
      <div className="profile-extra-fields">{profileInputs(true)}</div>
     </details>
     <button data-testid="settings-save-profile-btn" disabled={busy||!fullName.trim()||!username.trim()||!email.trim()}>
      <Check size={15} aria-hidden="true"/><span>Lưu thay đổi</span>
     </button>
    </form>
   </section>
   <section className="settings-section">
    <div className="settings-section-title">
     <div><h3>Bảo mật</h3><p>{user.google_connected?'Bạn có thể tiếp tục đăng nhập bằng Google hoặc đổi mật khẩu ứng dụng.':'Đổi mật khẩu định kỳ để bảo vệ dữ liệu học tập.'}</p></div>
    </div>
    <form className="settings-form password-settings" onSubmit={changePassword}>
     <label>Mật khẩu hiện tại<input data-testid="settings-current-pwd-input" type="password" value={currentPassword} onChange={e=>setCurrentPassword(e.target.value)} autoComplete="current-password"/></label>
     <label>Mật khẩu mới<input data-testid="settings-new-pwd-input" type="password" value={newPassword} onChange={e=>setNewPassword(e.target.value)} placeholder="Tối thiểu 10 ký tự" autoComplete="new-password"/></label>
     <label>Nhập lại mật khẩu mới<input data-testid="settings-confirm-pwd-input" type="password" value={confirmPassword} onChange={e=>setConfirmPassword(e.target.value)} autoComplete="new-password"/></label>
     <button data-testid="settings-change-pwd-btn" disabled={busy||!currentPassword||!newPassword||!confirmPassword}>
      <Key size={15} aria-hidden="true"/><span>Đổi mật khẩu</span>
     </button>
    </form>
   </section>
   <section className="settings-section account-actions">
    <div><h3>Phiên đăng nhập</h3><p>Đăng xuất hoặc chuyển sang tài khoản khác.</p></div>
    <button data-testid="settings-logout-btn" onClick={onLogout}><LogOut size={15} aria-hidden="true"/><span>Đăng xuất</span></button>
   </section>
  </div>
 </aside>;
}

function AdvisorApp({token,user,onUserChange,onLogout}:{
  token:string;
  user:PortalUser;
  onUserChange:(user:PortalUser)=>void;
  onLogout:()=>void;
}){
 const sessionStorageKey=`hnue-advisor-session-${user.id}`;
 // A question typed on the signed-out home opens in a new chat as an unsent draft.
 // Read during render (StrictMode renders twice), cleared once mounted.
 const pendingQuestion=useRef(readPendingQuestion());
 useEffect(clearPendingQuestion,[]);
 const initialId=useRef(pendingQuestion.current?makeSessionId():localStorage.getItem(sessionStorageKey)||makeSessionId());
 const [sessionId,setSessionId]=useState(initialId.current),[sessions,setSessions]=useState<SessionSummary[]>([]);
 const serviceStatus=useServiceStatus(),[answerRatings,setAnswerRatings]=useState<Record<string,AnswerRating>>({});
 const [summaryConsent,setSummaryConsent]=useState(false),[consentSaving,setConsentSaving]=useState(false),[consentError,setConsentError]=useState('');
 const [profileConsent,setProfileConsent]=useState<boolean|null>(null),[profileSaving,setProfileSaving]=useState(false);
 const [accountProfile,setAccountProfile]=useState<AccountProfile|null>(null);
 useEffect(()=>{let cancelled=false;api<AccountProfile>('/advisor/account-profile').then(p=>{if(!cancelled)setAccountProfile(p)}).catch(()=>{/* the prompt simply stays hidden */});return()=>{cancelled=true}},[user.form_profile,user.program]);
 async function updateProfileConsent(allow:boolean){
  const current=activeSession.current;setProfileSaving(true);
  try{const result=await api<{session_id:string;profile_consent:boolean}>(`/advisor/sessions/${encodeURIComponent(current)}/profile-consent`,post({use_account_profile:allow}));if(activeSession.current===current)setProfileConsent(result.profile_consent);setSessions(value=>value.map(item=>item.session_id===current?{...item,profile_consent:result.profile_consent}:item))}
  catch(e){setError(e instanceof Error?e.message:'Không thể lưu lựa chọn hồ sơ')}
  finally{setProfileSaving(false)}
 }
 const [question,setQuestion]=useState(''),[messages,setMessages]=useState<Chat[]>([]),[working,setWorking]=useState(false),[ready,setReady]=useState(false),[error,setError]=useState('');
 const inFlight=useRef(false),activeSession=useRef(sessionId);
 const chatCache=useRef<Record<string,Chat[]>>({}),drafts=useRef<Record<string,string>>(pendingQuestion.current?{[initialId.current]:pendingQuestion.current}:{});
 const runs=useRef(new Map<string,{turnId:string;controller:AbortController}>());
 const [running,setRunning]=useState<Record<string,boolean>>({}),[stopping,setStopping]=useState<Record<string,boolean>>({});
 const [progress,setProgress]=useState<Record<string,string>>({});
 useEffect(()=>{
  const current=sessionId,run=runs.current.get(current);
  if(!running[current]||!run)return;
  let disposed=false,timer:ReturnType<typeof setTimeout>|undefined;
  const controller=new AbortController();
  async function poll(){
   try{
    const state=await api<{status:string;turn_id:string;message?:string}>(`/advisor/sessions/${encodeURIComponent(current)}/progress?turn_id=${encodeURIComponent(run!.turnId)}`,{signal:controller.signal});
    if(!disposed&&runs.current.get(current)===run&&state.status==='RUNNING'&&state.message)setProgress(value=>({...value,[current]:state.message!}));
   }catch{/* Progress failure must not cancel or repeat the chat request. */}
   if(!disposed)timer=setTimeout(poll,1000);
  }
  void poll();
  return()=>{disposed=true;if(timer)clearTimeout(timer);controller.abort()};
 },[sessionId,running[sessionId]]);
 const busy=working||Boolean(running[sessionId]||stopping[sessionId]);
 useEffect(()=>{const controller=new AbortController();setAnswerRatings({});api<{items:Record<string,AnswerRating>}>(`/advisor/sessions/${encodeURIComponent(sessionId)}/feedback`,{signal:controller.signal}).then(result=>setAnswerRatings(result.items)).catch(()=>{/* a chat with no saved turns has no ratings */});return()=>controller.abort()},[sessionId,messages.length]);
 function updateMessages(id:string,update:(messages:Chat[])=>Chat[]){const next=update(chatCache.current[id]||[]);chatCache.current[id]=next;if(activeSession.current===id)setMessages(next)}
 const [sidebarOpen,setSidebarOpen]=useState(false);
 const [usage,setUsage]=useState<UsageSummary|null>(null);
 const refreshUsage=useCallback(async()=>{try{setUsage(await api<UsageSummary>('/advisor/usage'))}catch{/* the widget keeps its last value; chat still works */}},[]);
 useEffect(()=>{void refreshUsage();const timer=setInterval(()=>void refreshUsage(),60000);return()=>clearInterval(timer)},[refreshUsage]);
 const quotaExhausted=Boolean(usage&&!usage.unlimited&&usage.remaining===0);
 const [drawer,setDrawer]=useState<'notifications'|'schedule'|'settings'|'stats'|'accounts'|null>(null),[inspectTarget,setInspectTarget]=useState<InspectTarget|null>(null),[expanded,setExpanded]=useState<string|null>(null);
 const notificationOpen=drawer==='notifications',scheduleOpen=drawer==='schedule',settingsOpen=drawer==='settings',statsOpen=drawer==='stats',accountsOpen=drawer==='accounts';

 function applySession(s:SessionState,preferCache=false){
  activeSession.current=s.session_id;setSessionId(s.session_id);localStorage.setItem(sessionStorageKey,s.session_id);
  setSummaryConsent(s.summary_model_consent===true);setConsentError('');setProfileConsent(s.profile_consent===true?true:s.profile_consent===false?false:null);
  const restored=historyMessages(s);
  if(!preferCache||!chatCache.current[s.session_id])chatCache.current[s.session_id]=restored;
  setMessages(chatCache.current[s.session_id]);setQuestion(drafts.current[s.session_id]||'');setInspectTarget(null);setExpanded(null);
 }
 async function refreshSessions(){setSessions(await api<SessionSummary[]>('/advisor/sessions'))}
 async function loadSession(id:string){const previous=chatCache.current[id],s=await api<SessionState>('/advisor/sessions',post({session_id:id}));applySession(s,runs.current.has(id)||previous!==chatCache.current[id])}
 useEffect(()=>{api<SessionState>('/advisor/sessions',post({session_id:initialId.current})).then(async s=>{applySession(s);await refreshSessions()}).catch((e:Error)=>setError(e.message)).finally(()=>setReady(true))},[]);
 function start(navigation=false){if(inFlight.current||!ready||(!navigation&&(runs.current.has(activeSession.current)||stopping[activeSession.current])))return false;inFlight.current=true;setWorking(true);setError('');return true}
 function finish(){inFlight.current=false;setWorking(false)}
 async function createChat(){if(!start(true))return;try{const next=await api<SessionState>('/advisor/sessions',post({session_id:makeSessionId()}));applySession(next);await refreshSessions()}catch(e){setError(e instanceof Error?e.message:'Không thể tạo cuộc trò chuyện')}finally{finish()}}
 async function openChat(id:string){if(id===activeSession.current||!start(true))return;try{await loadSession(id)}catch(e){setError(e instanceof Error?e.message:'Không thể mở cuộc trò chuyện')}finally{finish()}}
 const [jumpTarget,setJumpTarget]=useState<string|null>(null);
 async function openSearchHit(id:string,sequence?:number){
  await openChat(id);
  if(sequence===undefined)return;
  // Saved history renders exchanges as history-{index of the user message}; sequence is 1-based.
  setJumpTarget(`history-${sequence%2===1?sequence-1:sequence-2}`);
 }
 useEffect(()=>{if(!jumpTarget)return;const node=document.getElementById(jumpTarget);if(node){node.scrollIntoView({block:'center'});node.classList.add('exchange-jump');const timer=setTimeout(()=>node.classList.remove('exchange-jump'),2200);setJumpTarget(null);return()=>clearTimeout(timer)}},[jumpTarget,messages]);
 async function deleteChat(id:string){if(working||!window.confirm('Xóa cuộc trò chuyện này?'))return;if(!start(true))return;try{await stopChat(id);await api(`/advisor/sessions/${id}`,{method:'DELETE'});const remaining=(await api<SessionSummary[]>('/advisor/sessions')).filter(s=>s.session_id!==id);if(id===activeSession.current){if(remaining.length)await loadSession(remaining[0].session_id);else applySession(await api<SessionState>('/advisor/sessions',post({session_id:makeSessionId()})))}await refreshSessions()}catch(e){setError(e instanceof Error?e.message:'Không thể xóa cuộc trò chuyện')}finally{finish()}}
 async function renameChat(id:string,title:string){
  const next=title.trim();if(!next)return;
  try{
   const result=await api<{session_id:string;title:string}>(`/advisor/sessions/${encodeURIComponent(id)}`,{method:'PATCH',body:JSON.stringify({title:next})});
   setSessions(value=>value.map(item=>item.session_id===id?{...item,title:result.title}:item));
  }catch(e){setError(e instanceof Error?e.message:'Không thể đổi tên cuộc trò chuyện')}
 }
 async function regenerate(index:number){
  const current=activeSession.current,turn=chatCache.current[current]?.[index];
  if(!turn||busy||inFlight.current||runs.current.has(current))return;
  if(turn.answer)await editMessage(index,turn.question);
  else{setError('');await requestReply(current,turn.question)}
 }
 async function updateSummaryConsent(allow:boolean){
  if(!start(true))return;const current=activeSession.current;setConsentSaving(true);setConsentError('');
  try{
   const result=await api<{session_id:string;summary_model_consent:boolean}>(`/advisor/sessions/${encodeURIComponent(current)}/context-consent`,post({allow_model_summary:allow}));
   const enabled=result.summary_model_consent===true;
   if(activeSession.current===current)setSummaryConsent(enabled);
   setSessions(value=>value.map(item=>item.session_id===current?{...item,summary_model_consent:enabled}:item));
  }catch(e){if(activeSession.current===current)setConsentError(e instanceof Error?e.message:'Không thể cập nhật tùy chọn tóm tắt')}
  finally{setConsentSaving(false);finish()}
 }
 async function requestReply(current:string,text:string,edit?:{index:number;sequence?:number;lastRequestId?:string}){
  if(runs.current.has(current))return;
  const turnId=crypto.randomUUID(),id=`turn-${turnId}`,controller=new AbortController(),run={turnId,controller};
  const previous=chatCache.current[current]||[];
  const sequence=edit?.sequence||((previous.filter(m=>m.answer).at(-1)?.sequence||-1)+2);
  runs.current.set(current,run);setRunning(value=>({...value,[current]:true}));
  setProgress(value=>({...value,[current]:'Đang xử lý yêu cầu.'}));
  updateMessages(current,m=>[...(edit?m.slice(0,edit.index):m.filter(turn=>turn.answer)),{id,question:text,sequence}]);
  setTimeout(()=>void refreshUsage(),800);
  try{
   const answer=await api<Reply>('/advisor/chat',{...post({session_id:current,message:text,turn_id:turnId,...(edit?.sequence&&edit.lastRequestId?{edit_from_sequence:edit.sequence,expected_last_request_id:edit.lastRequestId}:{})}),signal:controller.signal});
   updateMessages(current,m=>m.map(turn=>turn.id===id?{...turn,answer}:turn));
   if(edit){const s=await api<SessionState>(`/advisor/sessions/${current}`);updateMessages(current,()=>historyMessages(s))}
   await refreshSessions();void refreshUsage();
  }catch(e){
   void refreshUsage();
   if(!(e instanceof DOMException&&e.name==='AbortError')){
    const message=e instanceof Error?e.message:'Không thể gửi câu hỏi';
    if(edit){const s=await api<SessionState>(`/advisor/sessions/${current}`).catch(()=>null);if(s){chatCache.current[current]=historyMessages(s);if(activeSession.current===current)setMessages(chatCache.current[current])}}
    else updateMessages(current,m=>m.map(turn=>turn.id===id?{...turn,sequence:undefined,error:message}:turn));
    if(activeSession.current===current)setError(message);
   }
  }finally{if(runs.current.get(current)===run){runs.current.delete(current);setRunning(value=>({...value,[current]:false}))}}
 }
 async function send(event?:FormEvent){event?.preventDefault();const text=question.trim(),current=activeSession.current;if(!text||!ready||inFlight.current||runs.current.has(current)||stopping[current]||quotaExhausted)return;setError('');setQuestion('');drafts.current[current]='';await requestReply(current,text)}
 async function stopChat(current:string){
  const run=runs.current.get(current);if(!run)return;
  setStopping(value=>({...value,[current]:true}));
  try{
   await api(`/advisor/sessions/${current}/cancel`,post({turn_id:run.turnId}));
   run.controller.abort();
   const s=await api<SessionState>(`/advisor/sessions/${current}`);
   updateMessages(current,()=>historyMessages(s));await refreshSessions();
   if(runs.current.get(current)===run){runs.current.delete(current);setRunning(value=>({...value,[current]:false}))}
  }finally{setStopping(value=>({...value,[current]:false}))}
 }
 async function editMessage(index:number,text:string){
  const current=activeSession.current;if(!text.trim()||!start(true))return;
  let replacement:{index:number;sequence?:number;lastRequestId?:string}|undefined;
  try{
   const old=chatCache.current[current]?.[index];if(!old)return;
   await stopChat(current);
   const latest=chatCache.current[current]||[],target=latest[index]||old;
   replacement={index,sequence:target.answer?target.sequence:undefined,lastRequestId:latest.filter(m=>m.answer).at(-1)?.answer?.request_id};
   setInspectTarget(null);
  }catch(e){if(activeSession.current===current)setError(e instanceof Error?e.message:'Không thể sửa tin nhắn')}finally{finish()}
  if(replacement)await requestReply(current,text.trim(),replacement);
 }

 const openSchedule=()=>{setInspectTarget(null);setDrawer('schedule')};
 const openNotifications=()=>{setInspectTarget(null);setDrawer('notifications')};
 const openSettings=()=>{setInspectTarget(null);setDrawer('settings')};
 const composerInput=useRef<HTMLTextAreaElement>(null);
 // One-line composer that grows with the text, up to the CSS max-height.
 useEffect(()=>{const input=composerInput.current;if(!input)return;input.style.height='auto';input.style.height=`${input.scrollHeight}px`},[question]);
 // Inside the landing page, overlays must escape its stacking contexts and scroll rail.
 const overlay=(node:ReactNode)=>node;
 const firstName=(user.full_name||user.username).trim().split(/\s+/).pop();
 return <div className={`app advisor-ui ${inspectTarget?'inspector-open':''} ${sidebarOpen?'sidebar-open':''}`}>
  <aside className="app-sidebar" id="conversation-sidebar">
   <div className="sidebar-brand">
    <div className="sidebar-brand-crest-wrap">
     <img src="/assets/logo-hnue.png" alt="HNUE Logo" className="sidebar-brand-crest"/>
     <div className="sidebar-crest-glow" aria-hidden="true"/>
    </div>
    <div className="sidebar-brand-text">
     <b>HNUE Advisor</b>
     <small>Cố vấn học tập AI 2026</small>
    </div>
   </div>
   <ThreadSidebar sessions={sessions} active={sessionId} busy={working} running={running} createChat={()=>{setSidebarOpen(false);void createChat()}} openChat={id=>{setSidebarOpen(false);void openChat(id)}} openSearchHit={(id,sequence)=>{setSidebarOpen(false);void openSearchHit(id,sequence)}} deleteChat={deleteChat} renameChat={renameChat}/>
   <nav className="primary-nav" aria-label="Điều hướng chính">
    <button className="active" data-testid="nav-chat-btn" onClick={()=>setSidebarOpen(false)}>
     <MessageSquare size={15} aria-hidden="true"/><span>Trò chuyện</span>
    </button>
    <button data-testid="nav-schedule-btn" onClick={()=>{setSidebarOpen(false);openSchedule()}}>
     <Calendar size={15} aria-hidden="true"/><span>Lịch học</span>
    </button>
    <button data-testid="nav-notifications-btn" onClick={()=>{setSidebarOpen(false);openNotifications()}}>
     <Bell size={15} aria-hidden="true"/><span>Thông báo</span>
    </button>
    {user.role==='ADMIN'&&<button data-testid="nav-stats-btn" onClick={()=>{setSidebarOpen(false);setInspectTarget(null);setDrawer('stats')}}>
     <BarChart3 size={15} aria-hidden="true"/><span>Thống kê</span>
    </button>}
    {user.role==='ADMIN'&&<button data-testid="nav-accounts-btn" onClick={()=>{setSidebarOpen(false);setInspectTarget(null);setDrawer('accounts')}}>
     <Users size={15} aria-hidden="true"/><span>Tài khoản</span>
    </button>}
   </nav>
   <UsageMeterCard usage={usage} compact onOpen={()=>{setSidebarOpen(false);openSettings()}}/>
   <button className="sidebar-account" data-testid="sidebar-account-btn" onClick={()=>{setSidebarOpen(false);openSettings()}} aria-label="Mở hồ sơ và cài đặt">
    <div className="sidebar-account-avatar">{(user.full_name||user.username).slice(0,1).toUpperCase()}</div>
    <div className="sidebar-account-info">
     <b>{user.full_name||user.username}</b>
     <small>{user.role==='ADMIN'?'Quản trị viên':user.account_type==='hnue'?'Sinh viên':user.google_connected?'Tài khoản ngoài trường':'Tài khoản thường'}</small>
    </div>
    <Settings className="sidebar-account-icon" aria-hidden="true"/>
   </button>
  </aside>

  <section className="app-frame">
   <header className="app-topbar">
    <div className="topbar-title">
     <button className="sidebar-toggle" data-testid="sidebar-toggle-btn" type="button" aria-expanded={sidebarOpen} aria-controls="conversation-sidebar" onClick={()=>setSidebarOpen(value=>!value)}>
      <PanelLeft size={18} aria-hidden="true"/>
     </button>
     <div className="topbar-brand-group">
      <img src="/assets/logo-hnue.png" alt="HNUE" className="topbar-crest-mini" />
      <div>
       <h1>HNUE Advisor</h1>
       <span>Cố vấn học tập AI 2026</span>
      </div>
     </div>
    </div>
    <div className="topbar-meta">
     <button data-testid="topbar-settings-btn" onClick={openSettings}><Settings size={14} aria-hidden="true"/><span>Cài đặt</span></button>
     <button className="topbar-new-chat" data-testid="topbar-new-chat-btn" disabled={!ready||working} onClick={createChat}>
      <Plus size={15} aria-hidden="true"/><span>Chat mới</span>
     </button>
    </div>
   </header>

   {error&&<div className="error" role="alert">
    <AlertCircle size={16} aria-hidden="true"/>
    <span>{error}</span>
    <button aria-label="Đóng thông báo lỗi" onClick={()=>setError('')}><X size={14} aria-hidden="true"/></button>
   </div>}

   <div className="workspace">
    <main className="chat-shell">
     <section className={`chat ${messages.length===0?'chat-empty':''}`}>
      <div className="conversation" aria-label="Nội dung hội thoại">

       {messages.length===0&&<div className="welcome">
        <div className="welcome-greeting">
         <h2><span>Xin chào, {firstName}</span></h2>
         <p>Hôm nay bạn cần tư vấn điều gì?</p>
        </div>
        <div className="welcome-suggestion-grid">
         <button data-testid="suggestion-btn-1" disabled={!ready||busy} onClick={()=>setQuestion('Tìm giúp mình mẫu đơn xin xác nhận sinh viên')}>
          <div className="suggestion-icon"><FileText size={16} aria-hidden="true"/></div>
          <div className="suggestion-text">
           <b>Tìm biểu mẫu sinh viên</b>
           <small>Đơn hoãn thi, miễn giảm học phí, cấp bảng điểm</small>
          </div>
         </button>
         <button data-testid="suggestion-btn-2" disabled={!ready||busy} onClick={()=>setQuestion('Cho mình biết các học phần Giáo dục Quốc phòng - An ninh')}>
          <div className="suggestion-icon"><ShieldCheck size={16} aria-hidden="true"/></div>
          <div className="suggestion-text">
           <b>Các học phần GDQPAN</b>
           <small>Nội dung học và điều kiện hoàn thành</small>
          </div>
         </button>
         <button data-testid="suggestion-btn-3" disabled={!ready||busy} onClick={()=>setQuestion('Quy định và thủ tục miễn giảm học phí như thế nào?')}>
          <div className="suggestion-icon"><BookOpen size={16} aria-hidden="true"/></div>
          <div className="suggestion-text">
           <b>Chính sách miễn giảm học phí</b>
           <small>Đối tượng chính sách, hồ sơ và thời hạn nộp</small>
          </div>
         </button>
        </div>
       </div>}
       {messages.map((m,index)=><div className={`exchange ${inspectTarget?.reply.request_id===m.answer?.request_id?'selected':''}`} id={m.id} key={m.id}>
        <UserMessage key={m.id} text={m.question} disabled={working||Boolean(stopping[sessionId])} edit={text=>editMessage(index,text)}/>
        {m.answer?<Answer reply={m.answer} inspect={()=>{setExpanded(null);setInspectTarget({question:m.question,reply:m.answer!})}} regenerate={index===messages.length-1?()=>void regenerate(index):undefined} disabled={busy} rating={answerRatings[m.answer.request_id]} onRated={(requestId,value)=>setAnswerRatings(current=>{const next={...current};if(value)next[requestId]=value;else delete next[requestId];return next})}/>:m.error?<div className="assistant failed" role="alert"><AlertCircle size={16} aria-hidden="true"/><span>{m.error}</span><button type="button" className="retry-turn" data-testid="retry-turn-btn" disabled={busy} onClick={()=>void regenerate(index)}><RefreshCw size={13} aria-hidden="true"/><span>Thử lại</span></button></div>:<Pending message={progress[sessionId]}/>}
       </div>)}
      </div>

      {accountProfile?.has_profile&&profileConsent===null&&!quotaExhausted&&<div className="profile-consent" role="group" aria-label="Dùng hồ sơ cá nhân" data-testid="profile-consent-prompt">
       <User size={15} aria-hidden="true"/>
       <div><b>Dùng hồ sơ trong Cài đặt cho cuộc trò chuyện này?</b><span>{accountProfile.summary}. Cố vấn sẽ dùng để tính học phí và tra quy định đúng khóa/ngành; chỉ gửi ba thông tin này, không gửi giấy tờ hay liên hệ.</span></div>
       <div className="profile-consent-actions">
        <button type="button" data-testid="profile-consent-yes" disabled={profileSaving} onClick={()=>void updateProfileConsent(true)}>Dùng</button>
        <button type="button" data-testid="profile-consent-no" disabled={profileSaving} onClick={()=>void updateProfileConsent(false)}>Không dùng</button>
       </div>
      </div>}
      <form className="composer" onSubmit={send} id="chat-composer">
       <textarea ref={composerInput} aria-label="Câu hỏi cho cố vấn" id="composer-textarea" data-testid="composer-textarea" disabled={!ready||working||quotaExhausted} rows={1} value={question} onChange={e=>{setQuestion(e.target.value);drafts.current[sessionId]=e.target.value}} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();void send()}}} placeholder={quotaExhausted?`Đã hết ${usage?.limit} lượt hỏi trong ${usage?.window_hours} giờ · mở lại lúc ${formatClock(usage?.next_slot_at)}`:'Hỏi cố vấn về quy chế, học phí, lịch học, biểu mẫu…'}/>
       <div className="composer-actions">
        <>{running[sessionId]||stopping[sessionId]?<button type="button" data-testid="composer-stop-btn" disabled={Boolean(stopping[sessionId])} onClick={()=>{void stopChat(sessionId).catch(e=>setError(e instanceof Error?e.message:'Không thể dừng trả lời'))}}>
         <Square size={14} aria-hidden="true"/><span className="sr-only">{stopping[sessionId]?'Đang dừng…':'Dừng trả lời'}</span>
        </button>:<button aria-label="Gửi câu hỏi" data-testid="composer-send-btn" disabled={!ready||working||!question.trim()}>
         <Send size={18} aria-hidden="true"/>
        </button>}</>
       </div>
      </form>
      <details className="context-consent" key={sessionId} data-testid="chat-context-settings">
       <summary>Tóm tắt chat dài <span>{summaryConsent?'Đang bật':'Đang tắt'}</span> · Hồ sơ <span>{profileConsent===true?'Đang dùng':'Không dùng'}</span></summary>
       <p id="context-consent-description">Cho phép gửi phần lịch sử cũ của cuộc trò chuyện này tới Gemini qua Vertex AI để tóm tắt. Có thể chứa thông tin bạn đã nhập. Không dùng cho chat khác.</p>
       <label><input type="checkbox" data-testid="chat-summary-consent" checked={summaryConsent} disabled={!ready||working||consentSaving} aria-describedby="context-consent-description" onChange={event=>{void updateSummaryConsent(event.target.checked)}}/><span>Cho phép tóm tắt cuộc trò chuyện này</span></label>
       {consentSaving&&<p role="status">Đang lưu tùy chọn…</p>}
       {consentError&&<p className="context-consent-error" role="alert">{consentError}</p>}
       <label className="profile-consent-toggle"><input type="checkbox" data-testid="chat-profile-consent" checked={profileConsent===true} disabled={!ready||working||profileSaving||!accountProfile?.has_profile} onChange={event=>{void updateProfileConsent(event.target.checked)}}/><span>Dùng hồ sơ cá nhân trong chat này{accountProfile?.has_profile?` (${accountProfile.summary})`:' — chưa có khóa/ngành trong Cài đặt'}</span></label>
      </details>
      <ServiceNotice status={serviceStatus}/>
      {quotaExhausted?<p className="composer-note composer-note-quota" role="status" data-testid="quota-exhausted-note"><Clock size={13} aria-hidden="true"/><span>Bạn đã dùng hết {usage?.limit} lượt hỏi trong {usage?.window_hours} giờ. Lượt tiếp theo mở lúc {formatClock(usage?.next_slot_at)}.</span></p>
      :<p className="composer-note">Câu trả lời có thể chưa đầy đủ. Hãy đối chiếu nguồn văn bản chính thức khi cần thiết.</p>}
     </section>
    </main>

   </div>
  </section>

  {sidebarOpen&&<button className="backdrop sidebar-backdrop" aria-label="Đóng danh sách hội thoại" onClick={()=>setSidebarOpen(false)}/>}
  {overlay(<>
  {drawer&&<button className="backdrop" aria-label="Đóng khung" onClick={()=>setDrawer(null)}/>}
  {inspectTarget&&<button className="backdrop inspector-backdrop" aria-label="Đóng hồ sơ minh chứng" onClick={()=>setInspectTarget(null)}/>}
  {inspectTarget&&<Inspector target={inspectTarget} expanded={expanded} setExpanded={setExpanded} close={()=>setInspectTarget(null)}/>}
  {notificationOpen&&<NotificationCenter token={token} user={user} close={()=>setDrawer(null)}/>}
  {scheduleOpen&&<ScheduleCenter sessionId={sessionId} close={()=>setDrawer(null)}/>}
  {settingsOpen&&<SettingsCenter token={token} user={user} usage={usage} onUserChange={onUserChange} onLogout={onLogout} close={()=>setDrawer(null)}/>}
  {statsOpen&&user.role==='ADMIN'&&<AdminStats token={token} close={()=>setDrawer(null)}/>}
  {accountsOpen&&user.role==='ADMIN'&&<AdminAccounts token={token} currentUserId={user.id} close={()=>setDrawer(null)}/>}
  </>)}
 </div>;
}

function historyMessages(s:SessionState):Chat[]{const restored:Chat[]=[];for(let i=0;i<s.history.length;i+=2)if(s.history[i]?.role==='user'&&s.history[i+1]?.role==='assistant')restored.push({id:`history-${i}`,question:s.history[i].content,sequence:i+1,answer:s.history[i+1].content});return restored}

function UserMessage({text,disabled,edit}:{text:string;disabled:boolean;edit:(text:string)=>Promise<void>}){
 const [open,setOpen]=useState(false),[editing,setEditing]=useState(false),[draft,setDraft]=useState(text),[feedback,setFeedback]=useState('');
 async function copy(){try{await navigator.clipboard.writeText(text);setFeedback('Đã sao chép')}catch{setFeedback('Không thể sao chép. Hãy chọn văn bản để sao chép.')}}
 return <div className="user-message">
  <div className="user">
   {editing?<form className="message-edit" onSubmit={event=>{event.preventDefault();void edit(draft).then(()=>setEditing(false))}}>
    <textarea aria-label="Sửa tin nhắn" value={draft} onChange={event=>setDraft(event.target.value)} autoFocus rows={3}/>
    <div>
     <button type="button" disabled={disabled} onClick={()=>{setEditing(false);setDraft(text)}}>Hủy sửa</button>
     <button disabled={disabled||!draft.trim()}>Lưu và gửi</button>
    </div>
   </form>:<button className="message-text" aria-label="Thao tác tin nhắn" aria-expanded={open} onClick={()=>setOpen(value=>!value)}>{text}</button>}
  </div>
  {open&&!editing&&<div className="message-actions">
   <button type="button" onClick={()=>void copy()}><Copy size={13} aria-hidden="true"/><span>Sao chép</span></button>
   <button type="button" disabled={disabled} onClick={()=>{setDraft(text);setEditing(true);setFeedback('')}}><Edit3 size={13} aria-hidden="true"/><span>Sửa</span></button>
   {feedback&&<small role="status">{feedback}</small>}
  </div>}
 </div>;
}

function ScheduleCenter({sessionId,close}:{sessionId:string;close:()=>void}){
 const [entries,setEntries]=useState<ScheduleEntry[]>([]),[preview,setPreview]=useState<ScheduleEntry[]>([]),[nextClass,setNextClass]=useState<ScheduleEntry|null>(null);
 const [tab,setTab]=useState<'week'|'import'>('week'),[method,setMethod]=useState<'paste'|'image'>('paste'),[pasteText,setPasteText]=useState('');
 const [loading,setLoading]=useState(true),[busy,setBusy]=useState(false),[error,setError]=useState(''),[warnings,setWarnings]=useState<string[]>([]);
 useEscapeClose(close);
 async function load(){setLoading(true);setError('');try{const result=await api<ApiResult<{entries:ScheduleEntry[];next_class:ScheduleEntry|null}>>(`/advisor/schedule?session_id=${encodeURIComponent(sessionId)}`);setEntries(result.data.entries);setNextClass(result.data.next_class)}catch(e){setError(e instanceof Error?e.message:'Không thể tải lịch học')}finally{setLoading(false)}}
 useEffect(()=>{void load()},[sessionId]);
 async function previewText(){if(!pasteText.trim())return;setBusy(true);setError('');try{const result=await api<ApiResult<{entries:ScheduleEntry[]}>>('/advisor/schedule/preview-text',post({session_id:sessionId,text:pasteText}));setPreview(result.data.entries);setWarnings(result.warnings||[])}catch(e){setError(e instanceof Error?e.message:'Không đọc được lịch đã dán')}finally{setBusy(false)}}
 async function previewImage(file:File){setBusy(true);setError('');try{const body=new FormData();body.append('session_id',sessionId);body.append('file',file);const result=await portalApi<ApiResult<{entries:ScheduleEntry[]}>>('/advisor/schedule/preview-image',sessionStorage.getItem('hnue-app-token')||'',{method:'POST',body});setPreview(result.data.entries);setWarnings(result.warnings||[])}catch(e){setError(e instanceof Error?e.message:'Không đọc được ảnh lịch học')}finally{setBusy(false)}}
 function update(index:number,key:keyof ScheduleEntry,value:string){setPreview(rows=>rows.map((row,i)=>i===index?{...row,[key]:value}:row))}
 async function save(){if(!preview.length)return;setBusy(true);setError('');try{await api('/advisor/schedule',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:sessionId,entries:preview})});setPasteText('');setPreview([]);setWarnings([]);setTab('week');await load()}catch(e){setError(e instanceof Error?e.message:'Không thể lưu lịch học')}finally{setBusy(false)}}
 async function clearSchedule(){if(!entries.length||!window.confirm('Xóa toàn bộ lịch học đã lưu?'))return;setBusy(true);try{await api(`/advisor/schedule?session_id=${encodeURIComponent(sessionId)}`,{method:'DELETE'});await load()}catch(e){setError(e instanceof Error?e.message:'Không thể xóa lịch học')}finally{setBusy(false)}}
 async function downloadCalendar(){setBusy(true);setError('');try{const response=await apiResponse(`/advisor/schedule.ics?session_id=${encodeURIComponent(sessionId)}`,sessionStorage.getItem('hnue-app-token')||'');const href=URL.createObjectURL(await response.blob()),link=document.createElement('a');link.href=href;link.download='hnue-lich-hoc.ics';link.click();URL.revokeObjectURL(href)}catch(e){setError(e instanceof Error?e.message:'Không thể tải lịch')}finally{setBusy(false)}}
 const baseDate=entries.length?new Date(`${entries[0].date}T00:00:00`):new Date(),monday=new Date(baseDate);monday.setDate(baseDate.getDate()-((baseDate.getDay()+6)%7));
 const days=Array.from({length:7},(_,index)=>{const day=new Date(monday);day.setDate(monday.getDate()+index);const iso=`${day.getFullYear()}-${String(day.getMonth()+1).padStart(2,'0')}-${String(day.getDate()).padStart(2,'0')}`;return{iso,label:day.toLocaleDateString('vi-VN',{weekday:'short'}),date:day.toLocaleDateString('vi-VN',{day:'2-digit',month:'2-digit'})}});
 return <section className="drawer schedule-center" role="dialog" aria-modal="true" aria-labelledby="schedule-title">
  <div className="drawer-head schedule-head">
   <div><small>HNUE · PERSONAL SCHEDULE</small><h2 id="schedule-title">Lịch học của bạn</h2></div>
   <button aria-label="Đóng lịch học" data-testid="schedule-close-btn" onClick={close}><X size={18} aria-hidden="true"/></button>
  </div>
  <div className="schedule-toolbar">
   <nav>
    <button className={tab==='week'?'active':''} data-testid="schedule-tab-week" onClick={()=>setTab('week')}>
     <Calendar size={14} aria-hidden="true"/><span>Tuần học</span>
    </button>
    <button className={tab==='import'?'active':''} data-testid="schedule-tab-import" onClick={()=>setTab('import')}>
     <Upload size={14} aria-hidden="true"/><span>Nhập lịch</span>
    </button>
   </nav>
   <div>
    <button className="clear-schedule" data-testid="schedule-clear-btn" disabled={busy||!entries.length} onClick={clearSchedule}>
     <Trash2 size={14} aria-hidden="true"/><span>Xóa lịch</span>
    </button>
    <button data-testid="schedule-download-ics-btn" disabled={busy||!entries.length} onClick={downloadCalendar}>
     <Download size={14} aria-hidden="true"/><span>Google Calendar (.ics)</span>
    </button>
   </div>
  </div>
  {error&&<div className="schedule-error" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span><button onClick={()=>setError('')}>Đóng</button></div>}
  <div className="schedule-body">
   {loading?<NoticeSkeleton/>:tab==='week'?<>
    <div className="schedule-overview">
     <div>
      <small>BUỔI HỌC TIẾP THEO</small>
      {nextClass?<>
       <h3>{nextClass.course_name}</h3>
       <p>{new Date(`${nextClass.date}T00:00:00`).toLocaleDateString('vi-VN',{weekday:'long',day:'2-digit',month:'2-digit'})} · {nextClass.start_time}–{nextClass.end_time} · Phòng {nextClass.room||'chưa rõ'}</p>
      </>:<>
       <h3>Chưa có lịch sắp tới</h3>
       <p>Nhập thời khóa biểu để hỏi AI về lịch hôm nay, ngày mai hoặc tuần này.</p>
      </>}
     </div>
     <span>{entries.length} ca học</span>
    </div>
    <div className="week-grid">
     {days.map(day=><section key={day.iso}>
      <header><b>{day.label}</b><small>{day.date}</small></header>
      <div>
       {entries.filter(row=>row.date===day.iso).map(row=><article key={`${row.course_code}-${row.start_time}`}>
        <time>{row.start_time}–{row.end_time}</time>
        <h4>{row.course_name}</h4>
        <b>{row.course_code}</b>
        <p>Phòng {row.room||'chưa rõ'}</p>
        {row.instructor&&<small>{row.instructor}</small>}
       </article>)}
       {!entries.some(row=>row.date===day.iso)&&<i>Trống</i>}
      </div>
     </section>)}
    </div>
   </>:<div className="schedule-import">
    <div className="section-intro"><div><small>IMPORT · REVIEW · SAVE</small><h3>Thêm thời khóa biểu</h3></div></div>
    <div className="import-method">
     <button className={method==='paste'?'active':''} data-testid="import-method-paste-btn" onClick={()=>setMethod('paste')}><FileText size={14} aria-hidden="true"/><span>Dán từ trang HNUE</span></button>
     <button className={method==='image'?'active':''} data-testid="import-method-image-btn" onClick={()=>setMethod('image')}><Upload size={14} aria-hidden="true"/><span>Chụp hoặc tải ảnh</span></button>
    </div>
    {method==='paste'?<div className="paste-schedule">
     <textarea rows={8} data-testid="paste-schedule-textarea" value={pasteText} onChange={e=>setPasteText(e.target.value)} placeholder="Dán bảng lịch học có hàng ngày và các ô môn học…"/>
     <button disabled={busy||!pasteText.trim()} data-testid="preview-schedule-text-btn" onClick={previewText}><FileText size={14} aria-hidden="true"/><span>Đọc lịch</span></button>
    </div>:<label className="image-drop">
     <Upload size={28} aria-hidden="true"/>
     <b>Chọn ảnh thời khóa biểu</b>
     <span>PNG, JPEG hoặc WebP · tối đa 8 MB · mỗi ảnh tính 1 lượt hỏi</span>
     <input type="file" accept="image/png,image/jpeg,image/webp" disabled={busy} onChange={e=>{const file=e.currentTarget.files?.[0];if(file)void previewImage(file)}}/>
    </label>}
    {warnings.length>0&&<div className="schedule-warnings"><div>{warnings.map(item=><p key={item}>{item}</p>)}</div></div>}
    {preview.length>0&&<div className="schedule-preview">
     <div className="preview-title"><div><small>BẢN XEM TRƯỚC</small><h3>Kiểm tra trước khi lưu</h3></div><button disabled={busy} data-testid="save-schedule-preview-btn" onClick={save}><Check size={14} aria-hidden="true"/><span>Lưu {preview.length} ca</span></button></div>
     {preview.map((row,index)=><article key={`${index}-${row.course_code}`}>
      <div className="preview-number">{index+1}</div>
      <div className="preview-fields">
       <label>Tên môn<input value={row.course_name} onChange={e=>update(index,'course_name',e.target.value)}/></label>
       <label>Mã môn<input value={row.course_code} onChange={e=>update(index,'course_code',e.target.value.toUpperCase())}/></label>
       <label>Ngày<input type="date" value={row.date} onChange={e=>update(index,'date',e.target.value)}/></label>
       <label>Bắt đầu<input type="time" value={row.start_time.slice(0,5)} onChange={e=>update(index,'start_time',e.target.value)}/></label>
       <label>Kết thúc<input type="time" value={row.end_time.slice(0,5)} onChange={e=>update(index,'end_time',e.target.value)}/></label>
       <label>Phòng<input value={row.room||''} onChange={e=>update(index,'room',e.target.value)}/></label>
       <label>Mã lớp<input value={row.class_code||''} onChange={e=>update(index,'class_code',e.target.value)}/></label>
       <label>Giảng viên<input value={row.instructor||''} onChange={e=>update(index,'instructor',e.target.value)}/></label>
       <label>Email GV<input value={row.instructor_email||''} onChange={e=>update(index,'instructor_email',e.target.value)}/></label>
      </div>
      <button className="preview-remove" aria-label="Xóa ca" onClick={()=>setPreview(rows=>rows.filter((_,i)=>i!==index))}><Trash2 size={15} aria-hidden="true"/></button>
     </article>)}
    </div>}
   </div>}
  </div>
 </section>;
}

function NotificationCenter({token,user,close}:{token:string;user:PortalUser;close:()=>void}){
 const [tab,setTab]=useState<'notices'|'emails'|'admin'>('notices'),[loading,setLoading]=useState(true),[error,setError]=useState('');
 const [notices,setNotices]=useState<PortalNotice[]>([]),[recipients,setRecipients]=useState<Recipient[]>([]),[allRecipients,setAllRecipients]=useState<Recipient[]>([]),[runs,setRuns]=useState<CrawlRun[]>([]);
 const [email,setEmail]=useState(''),[emailError,setEmailError]=useState(''),[actionBusy,setActionBusy]=useState(false),[emailEnabled,setEmailEnabled]=useState(true);

 useEscapeClose(close);

 async function load(currentToken:string,currentUser:PortalUser){
  setLoading(true);setError('');
  try{
   const [noticeData,recipientData]=await Promise.all([
    portalApi<{items:PortalNotice[]}>('/notifications',currentToken),portalApi<{items:Recipient[];email_delivery_enabled?:boolean}>('/notification-recipients',currentToken)
   ]);setNotices(noticeData.items);setRecipients(recipientData.items);setEmailEnabled(recipientData.email_delivery_enabled!==false);
   if(currentUser.role==='ADMIN'){
    const [runData,allData]=await Promise.all([portalApi<{items:CrawlRun[]}>('/admin/crawl-runs',currentToken),portalApi<{items:Recipient[]}>('/admin/recipients',currentToken)]);
    setRuns(runData.items);setAllRecipients(allData.items);
   }
  }catch(e){setError(e instanceof Error?e.message:'Không thể tải module thông báo')}finally{setLoading(false)}
 }
 useEffect(()=>{void load(token,user)},[token,user.id]);
 const normalizedEmail=email.trim().toLowerCase(),match=normalizedEmail.match(/^stu([0-9]{6,12})@hnue\.edu\.vn$/);
 async function addEmail(event:FormEvent){event.preventDefault();if(!match){setEmailError('Email phải có dạng stu[ID]@hnue.edu.vn');return}setActionBusy(true);setEmailError('');try{await portalApi('/notification-recipients',token,post({email:normalizedEmail}));setEmail('');if(user)await load(token,user)}catch(e){setEmailError(e instanceof Error?e.message:'Không thể thêm email')}finally{setActionBusy(false)}}
 async function removeEmail(id:number){if(!window.confirm('Ngừng gửi thông báo tới email này?'))return;setActionBusy(true);try{await portalApi(`/notification-recipients/${id}`,token,{method:'DELETE'});if(user)await load(token,user)}catch(e){setError(e instanceof Error?e.message:'Không thể xóa email')}finally{setActionBusy(false)}}
 async function runCrawl(){if(!user||user.role!=='ADMIN')return;setActionBusy(true);setError('');try{await portalApi('/admin/crawl',token,{method:'POST'});await load(token,user)}catch(e){setError(e instanceof Error?e.message:'Không thể đồng bộ')}finally{setActionBusy(false)}}

 return <section className="drawer notice-center" role="dialog" aria-modal="true" aria-labelledby="notice-center-title">
  <div className="drawer-head notice-head">
   <div><small>HNUE · AUTOMATION</small><h2 id="notice-center-title">Trung tâm thông báo</h2></div>
   <button aria-label="Đóng thông báo" data-testid="notice-close-btn" onClick={close}><X size={18} aria-hidden="true"/></button>
  </div>
  <div className="notice-user">
   <div><span>{(user.full_name||user.username).slice(0,1).toUpperCase()}</span><p><b>{user.full_name||user.username}</b><small>{user.email||user.username}</small></p></div>
   <em>{user.role==='ADMIN'?'Quản trị viên':'Sinh viên'}</em>
  </div>
  <nav className="notice-tabs" role="tablist">
   <button role="tab" aria-selected={tab==='notices'} className={tab==='notices'?'active':''} data-testid="notice-tab-notices" onClick={()=>setTab('notices')}><Bell size={14} aria-hidden="true"/><span>Thông báo ({notices.length})</span></button>
   <button role="tab" aria-selected={tab==='emails'} className={tab==='emails'?'active':''} data-testid="notice-tab-emails" onClick={()=>setTab('emails')}><Mail size={14} aria-hidden="true"/><span>Email nhận tin</span></button>
   {user.role==='ADMIN'&&<button role="tab" aria-selected={tab==='admin'} className={tab==='admin'?'active':''} data-testid="notice-tab-admin" onClick={()=>setTab('admin')}><Layers size={14} aria-hidden="true"/><span>Vận hành crawler</span></button>}
  </nav>
  {error&&<div className="notice-error" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span><button onClick={()=>setError('')}>Đóng</button></div>}
  <div className="drawer-content notice-content">
   {loading?<NoticeSkeleton/>:tab==='notices'?<div className="notice-list">
    <div className="section-intro"><div><small>30 NGÀY GẦN NHẤT</small><h3>Thông báo đào tạo</h3></div><span>{notices.length} tin</span></div>
    {notices.length===0?<EmptyNotice text="Chưa có thông báo trong khoảng thời gian này."/>:notices.map(item=><article className="notice-card" key={item.id}>
     <div><span>{item.label||'Thông báo'}</span><time>{new Date(item.published_at).toLocaleDateString('vi-VN')}</time></div>
     <h4>{item.title}</h4>
     {item.highlights.length>0?<ul className="notice-highlights">{item.highlights.map((line,index)=><li key={index}>{line}</li>)}</ul>:item.highlight_mode!=='TITLE_ONLY'&&item.summary&&<p>{item.summary}</p>}
     <a href={item.source_url} target="_blank" rel="noreferrer"><span>Xem bản gốc</span><ExternalLink size={12} aria-hidden="true"/></a>
    </article>)}
   </div>:tab==='emails'?<div className="email-panel">
    <div className="section-intro"><div><small>DANH SÁCH NHẬN TIN</small><h3>Email sinh viên</h3></div><span>{recipients.length} email</span></div>
    {!emailEnabled&&<p className="usage-meter-tier" data-testid="email-delivery-off-note">Máy chủ chưa bật gửi email, nên hiện chưa có thư nào được gửi. Bạn vẫn xem được thông báo ngay trong app.</p>}
    <form className="email-form" onSubmit={addEmail}>
     <label>Email HNUE<div><input data-testid="email-recipient-input" value={email} onChange={e=>{setEmail(e.target.value);setEmailError('')}} placeholder={user?.email||"stu900000044@hnue.edu.vn"}/></div></label>
     <p className={emailError?'invalid':''}>{emailError||(match?`Mã sinh viên: ${match[1]}`:'Chỉ chấp nhận email sinh viên có tiền tố stu.')}</p>
     <button data-testid="email-recipient-add-btn" disabled={actionBusy||!email.trim()}><Plus size={14} aria-hidden="true"/><span>Thêm email</span></button>
    </form>
    <div className="recipient-list">
     {recipients.length===0?<EmptyNotice text="Chưa có email nhận thông báo."/>:recipients.map(item=><div key={item.id}>
      <span><b>{item.email}</b><small>Mã SV {item.student_id}</small></span>
      <button disabled={actionBusy} aria-label={`Xóa email ${item.email}`} onClick={()=>removeEmail(item.id)}><Trash2 size={14} aria-hidden="true"/></button>
     </div>)}
    </div>
   </div>:<AdminPanel runs={runs} recipients={allRecipients} busy={actionBusy} runCrawl={runCrawl}/>}
  </div>
 </section>;
}

function NoticeSkeleton(){return <div className="notice-skeleton">{[1,2,3,4].map(x=><div key={x}><i/><b/><span/></div>)}</div>}
function EmptyNotice({text}:{text:string}){return <div className="notice-empty"><p>{text}</p></div>}
function AdminPanel({runs,recipients,busy,runCrawl}:{runs:CrawlRun[];recipients:Recipient[];busy:boolean;runCrawl:()=>void}){
 return <div className="admin-panel">
  <div className="section-intro"><div><small>HỆ THỐNG</small><h3>Vận hành crawler</h3></div><button disabled={busy} data-testid="admin-run-crawl-btn" onClick={runCrawl}><RefreshCw size={14} aria-hidden="true"/><span>Đồng bộ ngay</span></button></div>
  <div className="admin-metrics">
   <span><b>{runs[0]?.fetched_count||0}</b>tin lần gần nhất</span>
   <span><b>{runs[0]?.inserted_count||0}</b>tin mới</span>
   <span><b>{recipients.filter(x=>x.is_active).length}</b>email hoạt động</span>
  </div>
  <h4>Lịch sử chạy</h4>
  <div className="run-list">
   {runs.length===0?<EmptyNotice text="Worker chưa chạy lần nào."/>:runs.map(run=><div key={run.id}>
    <span className={`run-dot ${run.status.toLowerCase()}`}/>
    <p><b>{run.status}</b><small>{new Date(run.started_at).toLocaleString('vi-VN')} · lấy {run.fetched_count}, mới {run.inserted_count}, gửi {run.sent_email_count}</small>{run.error_message&&<em>{run.error_message}</em>}</p>
   </div>)}
  </div>
  <h4>Toàn bộ email</h4>
  <div className="admin-recipient-list">
   {recipients.map(item=><span key={item.id}><b>{item.email}</b><small>{item.owner||'—'} · {item.is_active?'đang nhận':'đã tắt'}</small></span>)}
  </div>
 </div>;
}

function formatClock(value?:string|null){if(!value)return '—';const date=new Date(value);if(Number.isNaN(date.getTime()))return '—';const today=new Date();const sameDay=date.toDateString()===today.toDateString();return date.toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'})+(sameDay?'':' '+date.toLocaleDateString('vi-VN',{day:'2-digit',month:'2-digit'}))}
function formatNumber(value:number|null|undefined){return value===null||value===undefined?'—':value.toLocaleString('vi-VN')}
function formatTokens(value:number){return value>=1e6?`${(value/1e6).toLocaleString('vi-VN',{maximumFractionDigits:2})} tr`:value>=1e3?`${(value/1e3).toLocaleString('vi-VN',{maximumFractionDigits:1})} k`:String(value)}

function UsageMeterCard({usage,compact,onOpen}:{usage:UsageSummary|null;compact?:boolean;onOpen?:()=>void}){
 if(!usage)return compact?null:<p className="usage-empty">Chưa tải được mức sử dụng.</p>;
 const percent=usage.unlimited?100:usage.percent_remaining??0;
 const tone=usage.unlimited?'ok':percent<=10?'critical':percent<=30?'warning':'ok';
 const resetText=usage.unlimited?null:usage.remaining===0?`Mở lại lúc ${formatClock(usage.next_slot_at)}`:usage.used>0?`Đủ lượt lại lúc ${formatClock(usage.window_clear_at)}`:'Chưa dùng lượt nào trong cửa sổ này';
 const body=<>
  <div className="usage-meter-head">
   <span className="usage-meter-label"><Zap size={13} aria-hidden="true"/>{compact?'Lượt hỏi còn lại':`${usage.window_hours} giờ gần nhất`}</span>
   <b data-testid="usage-meter-value">{usage.unlimited?'Không giới hạn':`${usage.remaining}/${usage.limit}`}</b>
  </div>
  <div className={`usage-meter-bar tone-${tone}`} role="progressbar" aria-label="Phần trăm lượt hỏi còn lại" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}><span style={{width:`${percent}%`}}/></div>
  <div className="usage-meter-foot"><span>{usage.unlimited?`Đã dùng ${usage.used} lượt`:`Còn ${percent}%`}</span>{resetText&&<span>{resetText}</span>}</div>
  {!compact&&!usage.unlimited&&<p className="usage-meter-tier" data-testid="usage-failure-note">Câu trả lời bị lỗi do hệ thống không bị trừ lượt.</p>}
  {!compact&&usage.tier==='external'&&<p className="usage-meter-tier" data-testid="usage-tier-note">Tài khoản này có {usage.limit} lượt hỏi mỗi {usage.window_hours} giờ. Đăng nhập bằng Google trường @hnue.edu.vn để có hạn mức sinh viên.</p>}
 </>;
 if(compact)return <button type="button" className={`usage-meter usage-meter-compact tone-${tone}`} data-testid="sidebar-usage-meter" onClick={onOpen} title="Xem mức sử dụng">{body}</button>;
 return <div className={`usage-meter tone-${tone}`}>{body}</div>;
}

function BarChart({title,unit,days,value,format}:{title:string;unit:string;days:UsageDay[];value:(day:UsageDay)=>number;format?:(value:number)=>string}){
 const [hover,setHover]=useState<number|null>(null);
 const width=640,height=180,left=8,bottom=22,top=10;
 const max=Math.max(1,...days.map(value));
 const slot=(width-left)/Math.max(1,days.length),bar=Math.max(2,Math.min(28,slot-2));
 const fmt=format||formatNumber;
 const total=days.reduce((sum,day)=>sum+value(day),0);
 const label=(day:string)=>{const d=new Date(day+'T00:00:00');return `${d.getDate()}/${d.getMonth()+1}`};
 const every=days.length>14?Math.ceil(days.length/7):1;
 return <figure className="usage-chart">
  <figcaption><b>{title}</b><span>{fmt(total)} {unit} trong {days.length} ngày</span></figcaption>
  <div className="usage-chart-plot">
   <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title} theo ngày`} onMouseLeave={()=>setHover(null)}>
    <line x1={left} x2={width} y1={height-bottom} y2={height-bottom} className="usage-axis"/>
    {days.map((day,index)=>{const v=value(day),h=Math.round((height-bottom-top)*v/max),x=left+index*slot+(slot-bar)/2,y=height-bottom-h;return <g key={day.day} onMouseEnter={()=>setHover(index)} onFocus={()=>setHover(index)} tabIndex={-1}>
     <rect x={left+index*slot} y={top} width={slot} height={height-bottom-top} className="usage-hit"/>
     <rect x={x} y={y} width={bar} height={h} rx={h>4?3:0} className={`usage-bar ${hover===index?'is-hover':''}`}/>
     {index%every===0&&<text x={left+index*slot+slot/2} y={height-6} textAnchor="middle" className="usage-tick">{label(day.day)}</text>}
    </g>})}
   </svg>
   {hover!==null&&days[hover]&&<div className="usage-tooltip" role="status"><b>{new Date(days[hover].day+'T00:00:00').toLocaleDateString('vi-VN')}</b><span>{fmt(value(days[hover]))} {unit}</span></div>}
  </div>
 </figure>;
}

function AdminStats({token,close}:{token:string;close:()=>void}){
 const [days,setDays]=useState(30),[overview,setOverview]=useState<UsageOverview|null>(null),[users,setUsers]=useState<UsageUserRow[]>([]),[loading,setLoading]=useState(true),[error,setError]=useState(''),[tableView,setTableView]=useState(false);
 useEscapeClose(close);
 useEffect(()=>{const controller=new AbortController();setLoading(true);setError('');Promise.all([portalApi<UsageOverview>(`/admin/usage/overview?days=${days}`,token,{signal:controller.signal}),portalApi<UsageUserRow[]>(`/admin/usage/users?days=${days}`,token,{signal:controller.signal})]).then(([o,u])=>{setOverview(o);setUsers(u)}).catch(e=>{if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Không tải được thống kê')}).finally(()=>{if(!controller.signal.aborted)setLoading(false)});return()=>controller.abort()},[days,token]);
 const cost=(value:number|null)=>value===null?'Chưa cấu hình đơn giá':`$${value.toLocaleString('en-US',{maximumFractionDigits:4})}`;
 return <aside className="drawer stats-center" role="dialog" aria-modal="true" aria-labelledby="stats-title">
  <div className="drawer-head"><div><h2 id="stats-title">Thống kê sử dụng</h2><p>Người dùng, lượt hỏi và token Gemini · chỉ Admin xem được</p></div><button aria-label="Đóng thống kê" data-testid="stats-close-btn" onClick={close}><X size={18} aria-hidden="true"/></button></div>
  <div className="drawer-content stats-body">
   <div className="stats-toolbar" role="group" aria-label="Khoảng thời gian">
    {[7,30,90].map(option=><button key={option} type="button" className={days===option?'active':''} aria-pressed={days===option} onClick={()=>setDays(option)}>{option} ngày</button>)}
    <label className="stats-toggle"><input type="checkbox" checked={tableView} onChange={e=>setTableView(e.target.checked)}/>Xem dạng bảng</label>
   </div>
   {error&&<div className="settings-message error-message" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span></div>}
   {loading&&!overview&&<p className="usage-empty">Đang tải thống kê…</p>}
   {overview&&<>
    <div className="stats-tiles">
     <div className="stat-tile"><small>Tổng tài khoản</small><b data-testid="stat-total-users">{formatNumber(overview.users.total)}</b><span>{overview.users.new_in_window} mới trong {overview.days} ngày · {overview.users.admins} admin</span></div>
     <div className="stat-tile"><small>Hoạt động 7 ngày</small><b>{formatNumber(overview.users.active_7d)}</b><span>{overview.users.active_30d} trong 30 ngày</span></div>
     <div className="stat-tile"><small>Lượt hỏi</small><b>{formatNumber(overview.turns.in_window)}</b><span>{formatNumber(overview.turns.all_time)} từ trước đến nay{overview.turns.median_duration_ms!==null&&` · trung vị ${(overview.turns.median_duration_ms/1000).toFixed(1)} s`}</span></div>
     <div className="stat-tile"><small>Token Gemini</small><b>{formatTokens(overview.tokens.window_total)}</b><span>vào {formatTokens(overview.tokens.window_input)} · ra {formatTokens(overview.tokens.window_output)}</span></div>
     <div className="stat-tile" data-testid="stat-budget"><small>Ngân sách hôm nay</small><b>{overview.budget?.spent_today_usd==null?'—':cost(overview.budget.spent_today_usd)}</b><span>{overview.budget?.limit_usd!=null?`trần ${cost(overview.budget.limit_usd)} mỗi ngày${overview.budget.exhausted?' · đã hết':''}`:'Chưa đặt trần chi phí'}</span></div>
     <div className="stat-tile"><small>Chi phí ước tính</small><b>{overview.tokens.price_configured?cost(overview.tokens.window_cost_usd):'—'}</b><span>{overview.tokens.price_configured?`toàn bộ: ${cost(overview.tokens.all_time_cost_usd)}`:'Đặt GEMINI_PRICE_INPUT/OUTPUT_PER_MILLION để tính'}</span></div>
    </div>
    {tableView?<div className="stats-table-wrap"><table className="stats-table"><caption className="sr-only">Số liệu theo ngày</caption><thead><tr><th>Ngày</th><th>Người dùng mới</th><th>Tổng</th><th>Hoạt động</th><th>Lượt hỏi</th><th>Token vào</th><th>Token ra</th></tr></thead><tbody>{overview.by_day.map(day=><tr key={day.day}><td>{new Date(day.day+'T00:00:00').toLocaleDateString('vi-VN')}</td><td>{day.new_users}</td><td>{day.total_users}</td><td>{day.active_users}</td><td>{day.turns}</td><td>{formatNumber(day.input_tokens)}</td><td>{formatNumber(day.output_tokens)}</td></tr>)}</tbody></table></div>
    :<div className="stats-charts">
     <BarChart title="Lượt hỏi mỗi ngày" unit="lượt" days={overview.by_day} value={day=>day.turns}/>
     <BarChart title="Người dùng hoạt động mỗi ngày" unit="tài khoản" days={overview.by_day} value={day=>day.active_users}/>
     <BarChart title="Tài khoản mới mỗi ngày" unit="tài khoản mới" days={overview.by_day} value={day=>day.new_users}/>
     <BarChart title="Token Gemini mỗi ngày" unit="token" days={overview.by_day} value={day=>day.input_tokens+day.output_tokens} format={formatTokens}/>
    </div>}
    {Object.keys(overview.tokens.by_model).length>0&&<section className="stats-section"><h3>Theo model</h3><div className="stats-table-wrap"><table className="stats-table"><thead><tr><th>Model</th><th>Lần gọi</th><th>Token vào</th><th>Token ra</th><th>Tổng</th></tr></thead><tbody>{Object.entries(overview.tokens.by_model).sort((a,b)=>b[1].total_tokens-a[1].total_tokens).map(([name,row])=><tr key={name}><td>{name}</td><td>{formatNumber(row.calls)}</td><td>{formatNumber(row.input_tokens)}</td><td>{formatNumber(row.output_tokens)}</td><td>{formatNumber(row.total_tokens)}</td></tr>)}</tbody></table></div></section>}
    <section className="stats-section"><h3>Theo tài khoản · {overview.days} ngày</h3><p>Dùng cho tính phí: token là số model báo về, không ước lượng.</p><div className="stats-table-wrap"><table className="stats-table" data-testid="stats-users-table"><thead><tr><th>Tài khoản</th><th>MSSV</th><th>Lượt</th><th>Token vào</th><th>Token ra</th><th>Tổng</th>{overview.tokens.price_configured&&<th>Chi phí</th>}<th>Lần cuối</th></tr></thead><tbody>{users.map(row=><tr key={row.user_id}><td><b>{row.full_name||row.username}</b><small>{row.username}{row.role==='ADMIN'&&' · admin'}{row.account_type==='external'&&' · hạn mức thường'}</small></td><td>{row.student_id||'—'}</td><td>{row.turns}</td><td>{formatNumber(row.input_tokens)}</td><td>{formatNumber(row.output_tokens)}</td><td>{formatNumber(row.total_tokens)}</td>{overview.tokens.price_configured&&<td>{cost(row.cost_usd)}</td>}<td>{row.last_turn_at?new Date(row.last_turn_at).toLocaleString('vi-VN'):'—'}</td></tr>)}</tbody></table></div></section>
   </>}
   <AdminFeedback token={token}/>
  </div>
 </aside>;
}

type AdminFeedbackRow={id:number;rating:AnswerRating;comment:string|null;updated_at:string;account:string;question:string;answer:string};
function AdminFeedback({token}:{token:string}){
 const [filter,setFilter]=useState<'all'|AnswerRating>('all'),[data,setData]=useState<{counts:{UP:number;DOWN:number};items:AdminFeedbackRow[]}|null>(null),[error,setError]=useState('');
 useEffect(()=>{const controller=new AbortController();portalApi<{counts:{UP:number;DOWN:number};items:AdminFeedbackRow[]}>(`/admin/feedback?rating=${filter}`,token,{signal:controller.signal}).then(result=>{setData(result);setError('')}).catch(e=>{if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Không tải được đánh giá')});return()=>controller.abort()},[filter,token]);
 const options=[{value:'all',label:'Tất cả',count:data?data.counts.UP+data.counts.DOWN:null},{value:'DOWN',label:'Chưa đúng',count:data?.counts.DOWN??null},{value:'UP',label:'Hữu ích',count:data?.counts.UP??null}] as const;
 return <section className="stats-section admin-feedback" data-testid="admin-feedback"><h3>Đánh giá câu trả lời</h3><p>Do người dùng tự gửi. Chat đã xóa hoặc câu đã sửa sẽ không còn ở đây.</p>
  <div className="stats-toolbar" role="group" aria-label="Lọc đánh giá">{options.map(option=><button key={option.value} type="button" data-testid={`feedback-filter-${option.value}`} className={filter===option.value?'active':''} aria-pressed={filter===option.value} onClick={()=>setFilter(option.value)}>{option.label}{option.count===null?'':` (${option.count})`}</button>)}</div>
  {error&&<div className="settings-message error-message" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span></div>}
  {data&&data.items.length===0&&<p className="usage-empty">Chưa có đánh giá nào.</p>}
  {data&&data.items.length>0&&<ul className="feedback-list">{data.items.map(row=><li key={row.id} data-testid={`feedback-row-${row.id}`}>
   <div className="feedback-head"><em className={row.rating==='DOWN'?'is-down':'is-up'}>{row.rating==='DOWN'?'Chưa đúng':'Hữu ích'}</em><span>{row.account} · {new Date(row.updated_at).toLocaleString('vi-VN',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'})}</span></div>
   {row.comment&&<blockquote>{row.comment}</blockquote>}
   <dl><dt>Câu hỏi</dt><dd>{row.question||'—'}</dd><dt>Câu trả lời</dt><dd>{row.answer||'—'}</dd></dl>
  </li>)}</ul>}
 </section>;
}

type AdminAccount={id:number;username:string;full_name:string|null;email:string|null;student_id:string|null;role:'ADMIN'|'USER';is_active:boolean;google_connected:boolean;account_type:'hnue'|'external';created_at:string;turns_used:number;turn_limit:number|null;last_turn_at:string|null;active_sessions:number};
type AdminAccountList={items:AdminAccount[];counts:{all:number;active:number;locked:number};limit:number};
const ACCOUNT_FILTERS=[{value:'all',label:'Tất cả'},{value:'active',label:'Đang hoạt động'},{value:'locked',label:'Đã khóa'}] as const;
const accountSignIn=(row:AdminAccount)=>row.google_connected?(row.account_type==='hnue'?'Google trường':'Google cá nhân'):'Mật khẩu';
const accountDate=(value:string|null)=>value?new Date(value).toLocaleString('vi-VN',{day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit'}):'Chưa hỏi lần nào';

function AdminAccounts({token,currentUserId,close}:{token:string;currentUserId:number;close:()=>void}){
 const [query,setQuery]=useState(''),[filter,setFilter]=useState<'all'|'active'|'locked'>('all'),[data,setData]=useState<AdminAccountList|null>(null);
 const [loading,setLoading]=useState(true),[error,setError]=useState(''),[notice,setNotice]=useState(''),[busyId,setBusyId]=useState<number|null>(null);
 const [temporary,setTemporary]=useState<{name:string;password:string}|null>(null),[copied,setCopied]=useState(false),[reload,setReload]=useState(0);
 const closeDrawer=useCallback(()=>{if(temporary&&!window.confirm('Mật khẩu tạm sẽ không hiện lại sau khi đóng. Vẫn đóng?'))return;close()},[temporary,close]);
 useEscapeClose(closeDrawer);
 useEffect(()=>{
  const controller=new AbortController();
  const timer=setTimeout(()=>{
   setLoading(true);
   portalApi<AdminAccountList>(`/admin/accounts?q=${encodeURIComponent(query.trim())}&status=${filter}`,token,{signal:controller.signal})
    .then(result=>{setData(result);setError('')})
    .catch(e=>{if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Không tải được danh sách tài khoản')})
    .finally(()=>{if(!controller.signal.aborted)setLoading(false)});
  },query?250:0);
  return()=>{clearTimeout(timer);controller.abort()};
 },[query,filter,token,reload]);
 async function act(row:AdminAccount,action:string,done:string){
  setBusyId(row.id);setError('');setNotice('');
  try{await portalApi(`/admin/accounts/${row.id}/${action}`,token,{method:'POST'});setNotice(done);setReload(value=>value+1)}
  catch(e){setError(e instanceof Error?e.message:'Không thực hiện được thao tác')}
  finally{setBusyId(null)}
 }
 const nameOf=(row:AdminAccount)=>row.full_name||row.username;
 function lock(row:AdminAccount){if(window.confirm(`Khóa tài khoản ${nameOf(row)}? Người này sẽ bị đăng xuất ngay và không đăng nhập lại được cho tới khi bạn mở khóa.`))void act(row,'lock',`Đã khóa tài khoản ${nameOf(row)}.`)}
 function signOut(row:AdminAccount){if(window.confirm(`Đăng xuất ${nameOf(row)} khỏi mọi thiết bị?`))void act(row,'sign-out',`Đã đăng xuất ${nameOf(row)} khỏi mọi thiết bị.`)}
 async function resetPassword(row:AdminAccount){
  if(!window.confirm(`Đặt lại mật khẩu của ${nameOf(row)}? Mật khẩu cũ sẽ không dùng được nữa và người này bị đăng xuất khỏi mọi thiết bị.`))return;
  setBusyId(row.id);setError('');setNotice('');setCopied(false);
  try{const result=await portalApi<{temporary_password:string}>(`/admin/accounts/${row.id}/reset-password`,token,{method:'POST'});setTemporary({name:nameOf(row),password:result.temporary_password});setReload(value=>value+1)}
  catch(e){setError(e instanceof Error?e.message:'Không đặt lại được mật khẩu')}
  finally{setBusyId(null)}
 }
 async function copyTemporary(){if(!temporary)return;try{await navigator.clipboard.writeText(temporary.password);setCopied(true)}catch{setError('Không sao chép được. Hãy chép mật khẩu bằng tay.')}}
 const counts=data?.counts;
 return <aside className="drawer stats-center admin-accounts" role="dialog" aria-modal="true" aria-labelledby="accounts-title">
  <div className="drawer-head"><div><h2 id="accounts-title">Quản lý tài khoản</h2><p>Tìm, khóa và hỗ trợ tài khoản · chỉ Admin xem được</p></div><button aria-label="Đóng quản lý tài khoản" data-testid="accounts-close-btn" onClick={closeDrawer}><X size={18} aria-hidden="true"/></button></div>
  <div className="drawer-content stats-body">
   {temporary&&<section className="account-temporary" data-testid="account-temporary-password" aria-label="Mật khẩu tạm">
    <div><b>Mật khẩu tạm của {temporary.name}</b><p>Chỉ hiện một lần. Hãy gửi riêng cho chủ tài khoản và nhắc họ đổi mật khẩu trong Cài đặt.</p></div>
    <code>{temporary.password}</code>
    <div className="account-temporary-actions"><button type="button" data-testid="account-temporary-copy-btn" onClick={()=>void copyTemporary()}>{copied?<Check size={14} aria-hidden="true"/>:<Copy size={14} aria-hidden="true"/>}<span>{copied?'Đã sao chép':'Sao chép'}</span></button><button type="button" data-testid="account-temporary-done-btn" onClick={()=>setTemporary(null)}>Xong</button></div>
   </section>}
   <div className="account-toolbar">
    <label className="account-search"><Search size={15} aria-hidden="true"/><span className="sr-only">Tìm tài khoản</span><input data-testid="accounts-search-input" value={query} onChange={e=>setQuery(e.target.value)} placeholder="Tìm theo tên, tên đăng nhập, email hoặc MSSV" maxLength={80}/></label>
    <div className="stats-toolbar" role="group" aria-label="Lọc theo trạng thái">
     {ACCOUNT_FILTERS.map(option=><button key={option.value} type="button" data-testid={`accounts-filter-${option.value}`} className={filter===option.value?'active':''} aria-pressed={filter===option.value} onClick={()=>setFilter(option.value)}>{option.label}{counts?` (${counts[option.value]})`:''}</button>)}
    </div>
   </div>
   {error&&<div className="settings-message error-message" role="alert"><AlertCircle size={15} aria-hidden="true"/><span>{error}</span></div>}
   {notice&&<div className="settings-message success-message" role="status"><CheckCircle2 size={15} aria-hidden="true"/><span>{notice}</span></div>}
   {loading&&!data&&<p className="usage-empty">Đang tải danh sách tài khoản…</p>}
   {data&&data.items.length===0&&<p className="usage-empty" data-testid="accounts-empty">Không có tài khoản nào phù hợp.</p>}
   {data&&data.items.length>0&&<ul className="account-list" data-testid="accounts-list" aria-busy={loading}>
    {data.items.map(row=>{const self=row.id===currentUserId,busy=busyId===row.id;return <li key={row.id} className={row.is_active?'':'is-locked'} data-testid={`account-row-${row.id}`}>
     <div className="account-identity">
      <b>{nameOf(row)}{self&&<small> (bạn)</small>}</b>
      <span>@{row.username}{row.email?` · ${row.email}`:''}{row.student_id?` · MSSV ${row.student_id}`:''}</span>
      <div className="account-badges">
       {row.role==='ADMIN'&&<em className="badge-admin">Admin</em>}
       <em>{accountSignIn(row)}</em>
       {!row.is_active&&<em className="badge-locked">Đã khóa</em>}
      </div>
     </div>
     <dl className="account-facts">
      <div><dt>Lượt 24 giờ</dt><dd>{row.turn_limit===null?`${row.turns_used} · không giới hạn`:`${row.turns_used}/${row.turn_limit}`}</dd></div>
      <div><dt>Lần hỏi cuối</dt><dd>{accountDate(row.last_turn_at)}</dd></div>
      <div><dt>Đang đăng nhập</dt><dd>{row.active_sessions} phiên</dd></div>
     </dl>
     {!self&&<div className="admin-account-actions">
      {row.is_active
       ?<button type="button" className="account-danger" data-testid={`account-lock-${row.id}`} disabled={busy} onClick={()=>lock(row)}><Lock size={14} aria-hidden="true"/><span>Khóa</span></button>
       :<button type="button" data-testid={`account-unlock-${row.id}`} disabled={busy} onClick={()=>void act(row,'unlock',`Đã mở khóa tài khoản ${nameOf(row)}.`)}><LockOpen size={14} aria-hidden="true"/><span>Mở khóa</span></button>}
      {!row.google_connected&&<button type="button" data-testid={`account-reset-${row.id}`} disabled={busy} onClick={()=>void resetPassword(row)}><Key size={14} aria-hidden="true"/><span>Đặt lại mật khẩu</span></button>}
      {row.active_sessions>0&&<button type="button" data-testid={`account-signout-${row.id}`} disabled={busy} onClick={()=>signOut(row)}><LogOut size={14} aria-hidden="true"/><span>Đăng xuất</span></button>}
     </div>}
    </li>})}
   </ul>}
   {data&&counts&&data.items.length>=data.limit&&<p className="usage-empty">Đang hiện {data.limit} tài khoản mới nhất. Hãy tìm theo tên để thu hẹp.</p>}
  </div>
 </aside>;
}

function Highlighted({snippet}:{snippet:SearchSnippet}){
 const parts:ReactNode[]=[];let cursor=0;
 for(const [a,b] of snippet.ranges){if(a<cursor||b>snippet.text.length)continue;if(a>cursor)parts.push(snippet.text.slice(cursor,a));parts.push(<mark key={`${a}-${b}`}>{snippet.text.slice(a,b)}</mark>);cursor=b}
 if(cursor<snippet.text.length)parts.push(snippet.text.slice(cursor));
 return <>{parts}</>;
}

function ThreadSidebar({sessions,active,busy,running,createChat,openChat,openSearchHit,deleteChat,renameChat}:{sessions:SessionSummary[];active:string;busy:boolean;running:Record<string,boolean>;createChat:()=>void;openChat:(id:string)=>void;openSearchHit:(id:string,sequence?:number)=>void;deleteChat:(id:string)=>void;renameChat:(id:string,title:string)=>Promise<void>}){
 const [renaming,setRenaming]=useState<{id:string;draft:string}|null>(null),[saving,setSaving]=useState(false);
 const [query,setQuery]=useState(''),[hits,setHits]=useState<SearchHit[]|null>(null),[searching,setSearching]=useState(false),[searchError,setSearchError]=useState('');
 const trimmed=query.trim();
 useEffect(()=>{
  if(trimmed.length<2){setHits(null);setSearchError('');setSearching(false);return}
  const controller=new AbortController();setSearching(true);setSearchError('');
  const timer=setTimeout(()=>{api<SearchHit[]>(`/advisor/sessions/search?q=${encodeURIComponent(trimmed)}`,{signal:controller.signal}).then(result=>{setHits(result)}).catch(e=>{if(!controller.signal.aborted)setSearchError(e instanceof Error?e.message:'Không tìm được')}).finally(()=>{if(!controller.signal.aborted)setSearching(false)})},300);
  return()=>{clearTimeout(timer);controller.abort()};
 },[trimmed]);
 // Escape unmounts the input, which also fires blur; the ref stops that blur from saving the draft.
 const cancelled=useRef(false);
 function cancelRename(){cancelled.current=true;setRenaming(null)}
 async function commitRename(){
  if(cancelled.current){cancelled.current=false;return}
  if(!renaming||saving)return;
  const {id,draft}=renaming,title=draft.trim(),current=sessions.find(s=>s.session_id===id);
  if(!title||title===current?.title){setRenaming(null);return}
  setSaving(true);try{await renameChat(id,title)}finally{setSaving(false);setRenaming(null)}
 }
 return <section className="thread-sidebar" aria-label="Danh sách cuộc trò chuyện">
  <button className="new-chat" data-testid="sidebar-new-chat-btn" disabled={busy} onClick={createChat}>
   <Plus size={16} aria-hidden="true"/><span>Chat mới</span>
  </button>
  <div className="thread-search">
   <Search size={14} aria-hidden="true"/>
   <input type="search" aria-label="Tìm trong lịch sử trò chuyện" data-testid="thread-search-input" placeholder="Tìm tiêu đề, câu hỏi, câu trả lời…" value={query} onChange={event=>setQuery(event.target.value)} onKeyDown={event=>{if(event.key==='Escape'){event.preventDefault();setQuery('')}}}/>
   {query&&<button type="button" aria-label="Xóa từ khóa" onClick={()=>setQuery('')}><X size={13} aria-hidden="true"/></button>}
  </div>
  {trimmed.length>=2?<div className="thread-list thread-search-results" data-testid="thread-search-results" aria-live="polite">
   <small>{searching?'Đang tìm…':hits&&hits.length>0?`${hits.length} cuộc trò chuyện khớp`:searchError?'':'Không có kết quả'}</small>
   {searchError&&<p className="thread-search-error" role="alert">{searchError}</p>}
   {hits?.map(hit=><div className={`search-hit ${hit.session_id===active?'active':''}`} key={hit.session_id}>
    <button className="search-hit-title" data-testid={`search-hit-${hit.session_id}`} disabled={busy} onClick={()=>openSearchHit(hit.session_id,hit.matches[0]?.sequence)}>
     <MessageSquare size={13} aria-hidden="true"/><b>{hit.title}</b>
     {hit.match_count>0&&<span className="search-hit-count">{hit.match_count}</span>}
    </button>
    {hit.matches.map(match=><button className={`search-hit-snippet role-${match.role}`} key={match.sequence} disabled={busy} onClick={()=>openSearchHit(hit.session_id,match.sequence)} title={match.role==='user'?'Câu hỏi của bạn':'Câu trả lời của cố vấn'}>
     <small>{match.role==='user'?'Bạn':'Cố vấn'}</small><span><Highlighted snippet={match.snippet}/></span>
    </button>)}
    {hit.match_count>hit.matches.length&&<small className="search-hit-more">+{hit.match_count-hit.matches.length} đoạn khác trong cuộc trò chuyện</small>}
   </div>)}
  </div>
  :<div className="thread-list">
   <small>Gần đây</small>
   {sessions.map(s=><div className={`thread ${s.session_id===active?'active':''} ${renaming?.id===s.session_id?'renaming':''}`} key={s.session_id}>
    {renaming?.id===s.session_id?<form className="thread-rename" onSubmit={event=>{event.preventDefault();void commitRename()}}>
     <input aria-label="Tên cuộc trò chuyện" data-testid={`thread-rename-input-${s.session_id}`} value={renaming.draft} maxLength={120} autoFocus disabled={saving} onChange={event=>setRenaming({id:s.session_id,draft:event.target.value})} onKeyDown={event=>{if(event.key==='Escape'){event.preventDefault();cancelRename()}}} onBlur={()=>void commitRename()}/>
     <button type="submit" aria-label="Lưu tên" title="Lưu" disabled={saving||!renaming.draft.trim()}><Check size={14} aria-hidden="true"/></button>
    </form>:<>
     <button className="thread-open" data-testid={`thread-open-${s.session_id}`} disabled={busy} onClick={()=>openChat(s.session_id)} onDoubleClick={()=>setRenaming({id:s.session_id,draft:s.title})}>
      <MessageSquare className="thread-open-icon" aria-hidden="true"/>
      <span><b>{s.title}</b>{running[s.session_id]&&<small><Sparkles size={11} className="spin" aria-hidden="true"/><span>Đang trả lời</span></small>}</span>
     </button>
     <div className="thread-actions">
      <button className="thread-rename-btn" data-testid={`thread-rename-${s.session_id}`} disabled={busy} aria-label={`Đổi tên ${s.title}`} title="Đổi tên" onClick={()=>setRenaming({id:s.session_id,draft:s.title})}>
       <Edit3 size={14} aria-hidden="true"/>
      </button>
      <button className="thread-delete" data-testid={`thread-delete-${s.session_id}`} disabled={busy} aria-label={`Xóa ${s.title}`} title="Xóa" onClick={()=>deleteChat(s.session_id)}>
       <Trash2 size={14} aria-hidden="true"/>
      </button>
     </div>
    </>}
   </div>)}
  </div>}
 </section>;
}

function Pending({message}:{message?:string}){
 return <div className="assistant pending" role="status">
  <Sparkles size={16} className="spin" aria-hidden="true"/>
  <span>{message||'Cố vấn đang tổng hợp câu trả lời'}<span className="pending-dots" aria-hidden="true">…</span></span>
 </div>;
}

const statusLabels:Record<string,string>={OK:'Đã xử lý',NEEDS_INPUT:'Cần thêm dữ liệu',NEEDS_CONFIRMATION:'Cần xác nhận',UNKNOWN:'Chưa thể kết luận',ERROR:'Có lỗi',AI_UNAVAILABLE:'AI chưa sẵn sàng',INFEASIBLE:'Không khả thi',UNSUPPORTED:'Chưa hỗ trợ',CANCELLED:'Đã dừng'};
function Status({value}:{value:string}){
 const isOk=value==='OK'||value==='COMPLETED'||value==='FEASIBLE';
 const isErr=value==='ERROR'||value==='AI_UNAVAILABLE'||value==='INFEASIBLE'||value==='FAILED';
 return <span className={`status ${value.toLowerCase()}`}>
  {isOk?<CheckCircle2 size={13} aria-hidden="true"/>:isErr?<AlertCircle size={13} aria-hidden="true"/>:<AlertTriangle size={13} aria-hidden="true"/>}
  <span>{statusLabels[value]||value.replaceAll('_',' ')}</span>
 </span>;
}

const presentationStatusLabels:Record<PresentationStatus,string>={VERIFIED:'Đã xác minh',PARTIAL:'Một phần',UNKNOWN:'Chưa xác định',NEEDS_INPUT:'Cần dữ liệu',FAILED:'Thất bại'};
const valueStatusLabels:Record<string,string>={VERIFIED:'Đã xác minh',TEST_VERIFIED:'Đã kiểm thử',USER_PROVIDED:'Người dùng cung cấp',AVAILABLE:'Đã có nguồn',PARTIAL:'Nguồn một phần',MISSING:'Chưa có nguồn',UNKNOWN:'Chưa xác định'};
const citationStatusLabels:Record<AdvisorCitation['verification_status'],string>={VERIFIED:'Đã xác minh',NEEDS_REVIEW:'Cần rà soát',REVOKED:'Đã thu hồi'};

function safeExternalUrl(value:string|null|undefined){
 if(!value)return null;
 try{const url=new URL(value);return (url.protocol==='https:'||url.protocol==='http:')&&!url.username&&!url.password?url.href:null}catch{return null}
}

function CitationSources({citations}:{citations:AdvisorCitation[]}){
 if(!citations.length)return null;
 return <section className="citation-sources" aria-label="Nguồn tài liệu">
  <header><div><h3>Nguồn tài liệu</h3><p>Nguồn và trích đoạn đã được đối chiếu từ văn bản chính thức.</p></div><span>{citations.length} trích dẫn</span></header>
  <div className="citation-list">{citations.map(citation=>{
   const sourceUrl=safeExternalUrl(citation.source_url),formUrl=safeExternalUrl(citation.form_url);
   const location=[citation.section,citation.page!=null?`Trang ${citation.page}`:null].filter(Boolean).join(' · ');
   return <article className={`citation-item citation-${citation.verification_status.toLowerCase()}`} key={`${citation.document_version_id}-${citation.chunk_id}`}>
    <div className="citation-heading">
     <div><b>{citation.document_title}</b>{location&&<small>{location}</small>}</div>
     <span>{citationStatusLabels[citation.verification_status]}</span>
    </div>
    <dl>
     <div><dt>Hiệu lực từ</dt><dd>{citation.effective_from||'Chưa xác định'}</dd></div>
     <div><dt>Phiên bản</dt><dd>#{citation.document_version_id}</dd></div>
    </dl>
    <div className="citation-links">
     {sourceUrl&&<a href={sourceUrl} target="_blank" rel="noopener noreferrer"><span>Nguồn gốc</span><ExternalLink size={12} aria-hidden="true"/></a>}
     {formUrl&&<a href={formUrl} target="_blank" rel="noopener noreferrer"><span>Biểu mẫu</span><ExternalLink size={12} aria-hidden="true"/></a>}
    </div>
    <details><summary>Xem trích đoạn</summary><pre>{citation.excerpt}</pre></details>
   </article>;
  })}</div>
 </section>;
}

function CatalogBrowser({initial}:{initial:CatalogPage}){
 const [catalog,setCatalog]=useState(initial),[loading,setLoading]=useState(false),[error,setError]=useState('');
 const [selected,setSelected]=useState<CatalogDetail|null>(null);
 const requestId=useRef(0);
 useEffect(()=>{requestId.current++;setCatalog(initial);setSelected(null);setError('');setLoading(false);return()=>{requestId.current++}},[initial]);
 async function load(group:string|null,page=1,query=catalog.query){
  const id=++requestId.current;setLoading(true);setError('');setSelected(null);
  const params=new URLSearchParams({page:String(page),page_size:String(catalog.page_size),query});
  if(group)params.set('group',group);
  try{const next=await api<CatalogPage>(`/knowledge/catalog?${params}`);if(id===requestId.current)setCatalog(next)}
  catch(e){if(id===requestId.current)setError(e instanceof Error?e.message:String(e))}
  finally{if(id===requestId.current)setLoading(false)}
 }
 async function open(item:CatalogItem){
  const id=++requestId.current;setLoading(true);setError('');setSelected(null);
  try{const detail=await api<CatalogDetail>(`/knowledge/catalog/${item.item_id}`);if(id===requestId.current)setSelected(detail)}
  catch(e){if(id===requestId.current)setError(e instanceof Error?e.message:String(e))}
  finally{if(id===requestId.current)setLoading(false)}
 }
 const showingList=Boolean(catalog.group||catalog.query.trim());
 return <div className="catalog-browser" aria-busy={loading}>
  <p className="catalog-note">Nguồn đã nhập và đọc được · {catalog.total_entries} mục. Mỗi biểu mẫu nhiều trang được tính một lần; phụ lục biểu mẫu được liệt kê riêng.</p>
  <div className="catalog-groups" aria-label="Nhóm tài liệu">
   {catalog.groups.map(group=><button key={group.key} type="button" disabled={loading} aria-pressed={catalog.group===group.key} onClick={()=>load(group.key)}>{group.label}<span>{group.count}</span></button>)}
   <button type="button" disabled={loading} aria-pressed={catalog.group==='ALL'} onClick={()=>load('ALL')}>Tất cả<span>{catalog.groups.reduce((n,g)=>n+g.count,0)}</span></button>
  </div>
  {catalog.query&&<p>Lọc tên: <b>{catalog.query}</b> · <button type="button" disabled={loading} onClick={()=>load(catalog.group,1,'')}>Xóa bộ lọc</button></p>}
  {showingList&&<>
   <p className="catalog-page-label">{catalog.group==='ALL'||!catalog.group?'Tất cả':catalog.groups.find(g=>g.key===catalog.group)?.label} · {catalog.total} mục · Trang {catalog.page}/{catalog.pages}</p>
   {catalog.items.length>0?<ol className="catalog-items" start={(catalog.page-1)*catalog.page_size+1}>{catalog.items.map(item=><li key={item.item_id}><button type="button" disabled={loading} title={item.title} onClick={()=>open(item)}>{item.title}</button></li>)}</ol>:<p>Không có mục phù hợp trong danh mục.</p>}
   <div className="catalog-pagination"><button type="button" disabled={loading||catalog.page<=1} onClick={()=>load(catalog.group,catalog.page-1)}>Trang trước</button><span>{catalog.page}/{catalog.pages}</span><button type="button" disabled={loading||catalog.page>=catalog.pages} onClick={()=>load(catalog.group,catalog.page+1)}>Trang sau</button></div>
  </>}
  {loading&&<p role="status">Đang tải danh mục…</p>}
  {error&&<p role="alert">{error}</p>}
  {selected&&<div className="catalog-preview"><h4>{selected.title}</h4><p>Ảnh và nguồn của mục đã chọn; phạm vi áp dụng xem trong tài liệu.</p><button type="button" onClick={()=>setSelected(null)}>Đóng xem trước</button>
   {selected.images.length>0?<div className="source-table-images">{selected.images.map((image,i)=><figure key={`${image.url}-${i}`}><figcaption>Phần {i+1}/{selected.images.length} · Trang PDF {image.pdf_page}</figcaption><a href={image.url} target="_blank" rel="noopener noreferrer"><img src={image.url} alt={`${selected.title} — phần ${i+1}`} loading="lazy"/></a></figure>)}</div>:<p>Mở nguồn để xem nội dung đầy đủ.</p>}
   {safeExternalUrl(selected.source_url)&&<a href={safeExternalUrl(selected.source_url)!} target="_blank" rel="noopener noreferrer">Mở văn bản gốc</a>}
  </div>}
 </div>;
}

function PresentationBlockView({block,index}:{block:PresentationBlock;index:number}){
 const headingId=`presentation-${index}-${block.block_id.replace(/[^A-Za-z0-9_-]/g,'-')}`;
 return <section className={`presentation-block presentation-type-${block.type} block-${block.status.toLowerCase()}`} aria-labelledby={headingId}>
  <header className="presentation-head">
   <div><h3 id={headingId}>{block.title}</h3>{block.description&&<p>{block.description}</p>}</div>
   <span className={`presentation-state ${block.status.toLowerCase()}`}>{presentationStatusLabels[block.status]}</span>
  </header>
  {block.type==='catalog'&&<CatalogBrowser initial={block.catalog}/>}
  {block.type==='metrics'&&<dl className="metric-strip">{block.metrics.map((item,itemIndex)=><div className={item.emphasis?'emphasis':''} key={`${item.label}-${itemIndex}`}><dt>{item.label}</dt><dd>{item.value}</dd>{item.detail&&<small>{item.detail}</small>}</div>)}</dl>}
  {block.type==='key_value'&&<dl className="key-value-list">{block.items.map((item,itemIndex)=><div key={`${item.label}-${itemIndex}`}><dt>{item.label}</dt><dd>{item.value}{item.status&&<span className={`value-state ${item.status.toLowerCase()}`}>{valueStatusLabels[item.status]||item.status.replaceAll('_',' ')}</span>}</dd></div>)}</dl>}
  {block.type==='table'&&<div className="presentation-table-wrap" role="region" aria-label={block.title} tabIndex={0}><table className="presentation-table"><caption className="sr-only">{block.title}</caption><thead><tr>{block.columns.map(column=><th className={`align-${column.align}`} scope="col" key={column.key}>{column.label}</th>)}</tr></thead><tbody>{block.rows.map((row,rowIndex)=><tr className={`${row.status?`row-${row.status.toLowerCase()}`:''} ${row.emphasis?'row-emphasis':''}`} key={rowIndex}>{block.columns.map(column=><td className={`align-${column.align}`} data-label={column.label} key={column.key}>{row.values[column.key]??'—'}</td>)}</tr>)}</tbody></table></div>}
  {block.type==='source_table'&&<div className="source-table-images">{block.images.filter(image=>/^\/api\/knowledge\/assets\/[a-f0-9]{64}\.png$/.test(image.url)).map((image,imageIndex)=><figure key={`${image.url}-${imageIndex}`}><figcaption>Phần {imageIndex+1}/{block.images.length} · Trang PDF {image.pdf_page}{image.role!=='TABLE_AND_CAPTION'?' · Ghi chú / ngữ cảnh':''}</figcaption><a href={image.url} target="_blank" rel="noopener noreferrer" aria-label={`Mở ảnh gốc phần ${imageIndex+1}`}><img src={image.url} alt={`${block.title} — phần ${imageIndex+1}, trang PDF ${image.pdf_page}`} loading="lazy"/></a></figure>)}{safeExternalUrl(block.source_url)&&<a href={safeExternalUrl(block.source_url)!} target="_blank" rel="noopener noreferrer">Mở văn bản gốc </a>}</div>}
  {block.type==='checklist'&&<ul className="presentation-checklist">{block.items.map((item,itemIndex)=><li className={`check-${item.state.toLowerCase()}`} key={`${item.label}-${itemIndex}`}><small className="check-state">{{DONE:'Hoàn tất',PENDING:'Chưa hoàn tất',WARNING:'Cần lưu ý',UNKNOWN:'Chưa xác định',INFO:'Thông tin'}[item.state]}</small><span><b>{item.label}</b>{item.detail&&<small>{item.detail}</small>}</span></li>)}</ul>}
  {block.type==='timeline'&&<ol className="presentation-timeline">{block.events.map((event,eventIndex)=><li key={`${event.title}-${eventIndex}`}><div><b>{event.title}</b>{(event.date||event.time)&&<time>{[event.date,event.time].filter(Boolean).join(' · ')}</time>}{event.detail&&<p>{event.detail}</p>}{event.meta.length>0&&<small>{event.meta.join(' · ')}</small>}</div></li>)}</ol>}
  {block.type==='notice'&&<div className={`presentation-notice notice-${block.tone}`}><div><p>{block.content}</p>{block.items.length>0&&<ul>{block.items.map((item,itemIndex)=><li key={`${itemIndex}-${item}`}>{item}</li>)}</ul>}</div></div>}
 </section>;
}

function answerPlainText(reply:Reply):string{
 const parts:string[]=[];
 if(reply.summary)parts.push(reply.summary);
 for(const section of reply.sections){const lines=[section.title,section.content,...section.items.map(item=>`- ${item}`)].filter(Boolean);if(lines.length)parts.push(lines.join('\n'))}
 return parts.join('\n\n').trim();
}

type AnswerRating='UP'|'DOWN';
function AnswerFeedbackControl({reply,rating,onRated}:{reply:Reply;rating?:AnswerRating;onRated:(requestId:string,value:AnswerRating|null)=>void}){
 const [draft,setDraft]=useState<AnswerRating|null>(null),[comment,setComment]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const path=`/advisor/sessions/${encodeURIComponent(reply.session_id)}/feedback/${encodeURIComponent(reply.request_id)}`;
 function choose(value:AnswerRating){setError('');setComment('');setDraft(current=>current===value?null:value)}
 async function submit(event:FormEvent){event.preventDefault();if(!draft)return;setBusy(true);setError('');try{await api(path,{method:'PUT',body:JSON.stringify({rating:draft,comment:comment.trim()||null})});onRated(reply.request_id,draft);setDraft(null)}catch(e){setError(e instanceof Error?e.message:'Chưa gửi được đánh giá')}finally{setBusy(false)}}
 async function remove(){setBusy(true);setError('');try{await api(path,{method:'DELETE'});onRated(reply.request_id,null)}catch(e){setError(e instanceof Error?e.message:'Chưa xóa được đánh giá')}finally{setBusy(false)}}
 return <>
  <button type="button" className={`answer-action${rating==='UP'||draft==='UP'?' is-selected':''}`} data-testid="feedback-up-btn" aria-pressed={rating==='UP'} aria-expanded={draft==='UP'} disabled={busy} onClick={()=>choose('UP')}><ThumbsUp size={13} aria-hidden="true"/><span>Hữu ích</span></button>
  <button type="button" className={`answer-action${rating==='DOWN'||draft==='DOWN'?' is-selected':''}`} data-testid="feedback-down-btn" aria-pressed={rating==='DOWN'} aria-expanded={draft==='DOWN'} disabled={busy} onClick={()=>choose('DOWN')}><ThumbsDown size={13} aria-hidden="true"/><span>Chưa đúng</span></button>
  {rating&&!draft&&<span className="answer-feedback-saved" data-testid="feedback-saved"><small role="status">Đã gửi đánh giá</small><button type="button" data-testid="feedback-remove-btn" disabled={busy} onClick={()=>void remove()}>Xóa</button></span>}
  {draft&&<form className="answer-feedback-form" data-testid="feedback-form" onSubmit={submit}>
   <label>{draft==='DOWN'?'Câu trả lời sai hoặc thiếu ở đâu? (không bắt buộc)':'Điều gì hữu ích? (không bắt buộc)'}<textarea data-testid="feedback-comment" rows={2} maxLength={500} value={comment} onChange={event=>setComment(event.target.value)}/></label>
   <p>Khi gửi, Admin xem được câu hỏi, câu trả lời này và tên tài khoản của bạn để cải thiện app.</p>
   <div><button type="submit" data-testid="feedback-submit-btn" disabled={busy}>{busy?'Đang gửi…':'Gửi đánh giá'}</button><button type="button" disabled={busy} onClick={()=>setDraft(null)}>Hủy</button></div>
  </form>}
  {error&&<small className="answer-feedback-error" role="alert">{error}</small>}
 </>;
}

function Answer({reply,inspect,regenerate,disabled,rating,onRated}:{reply:Reply;inspect:()=>void;regenerate?:()=>void;disabled?:boolean;rating?:AnswerRating;onRated:(requestId:string,value:AnswerRating|null)=>void}){
 const [feedback,setFeedback]=useState('');
 useEffect(()=>{if(!feedback)return;const timer=setTimeout(()=>setFeedback(''),2500);return()=>clearTimeout(timer)},[feedback]);
 async function copy(){const text=answerPlainText(reply);if(!text){setFeedback('Câu trả lời không có văn bản để sao chép.');return}try{await navigator.clipboard.writeText(text);setFeedback('Đã sao chép')}catch{setFeedback('Không thể sao chép. Hãy chọn văn bản để sao chép.')}}
 const warnings=[...new Set(reply.result_blocks.flatMap(block=>block.warnings||[]))];
 const presentationBlocks=reply.presentation_blocks||[],hasPresentation=presentationBlocks.length>0;
 const traces=reply.tool_calls||[],businessTraces=traces.filter(trace=>!trace.name.startsWith('__'));
 const hasDocumentSources=reply.sections.some(section=>section.title==='Nguồn tài liệu')&&businessTraces.length>0&&businessTraces.every(trace=>trace.name==='search_official_documents');
 const reviewNotes=new Set(reply.result_blocks.filter(block=>block.tool_name==='search_official_documents'&&block.status==='NEEDS_REVIEW').flatMap(block=>block.missing_data));
 const displayedItems=new Set(reply.sections.flatMap(section=>section.items));
 const missingInputs=reply.missing_inputs.filter(item=>!displayedItems.has(item)&&(!hasDocumentSources||!reviewNotes.has(item)));
 const hasEvidence=reply.intent!=='conversation'&&Boolean(reply.execution_plan?.length||reply.tool_calls?.length||reply.result_blocks?.length||reply.verification);
 return <div className="assistant">
  <span className="assistant-mark" aria-hidden="true"><Sparkles size={16}/></span>
  {['ERROR','AI_UNAVAILABLE','NEEDS_INPUT','NEEDS_CONFIRMATION','INFEASIBLE','UNSUPPORTED'].includes(reply.status)&&<div className="answer-status"><Status value={reply.status}/></div>}
  {reply.summary&&<p>{reply.summary}</p>}
  {reply.sections.length>0&&<div className="answer-narrative">{reply.sections.map((s,i)=><section key={`${s.title}-${i}`}><h3>{s.title}</h3>{s.content&&<p style={{whiteSpace:'pre-line'}}>{s.content}</p>}{s.items.length>0&&<ul>{s.items.map((x,j)=>{const url=safeExternalUrl(x);return <li key={`${j}-${x}`}>{url?<a href={url} target="_blank" rel="noopener noreferrer" style={{overflowWrap:'anywhere'}}>{x}</a>:x}</li>})}</ul>}</section>)}</div>}
  {hasPresentation&&<div className="presentation-stack">{presentationBlocks.map((block,index)=><PresentationBlockView block={block} index={index} key={block.block_id}/>)}</div>}
  <CitationSources citations={reply.citations||[]}/>
  {!hasPresentation&&warnings.length>0&&<div className="warnings"><AlertTriangle size={16} aria-hidden="true"/><div><b>Lưu ý</b><ul>{warnings.map((x,i)=><li key={`${i}-${x}`}>{x}</li>)}</ul></div></div>}
  {!hasPresentation&&missingInputs.length>0&&<div className="missing"><AlertCircle size={16} aria-hidden="true"/><div><b>Cần bổ sung</b><ul>{missingInputs.map((x,i)=><li key={`${i}-${x}`}>{x}</li>)}</ul></div></div>}
  <div className="answer-actions">
   {hasEvidence&&<button className="inspect-answer" data-testid="inspect-evidence-btn" onClick={inspect}><Search size={13} aria-hidden="true"/><span>Chi tiết kiểm chứng</span></button>}
   <button type="button" className="answer-action" data-testid="copy-answer-btn" onClick={()=>void copy()}><Copy size={13} aria-hidden="true"/><span>Sao chép</span></button>
   {regenerate&&<button type="button" className="answer-action" data-testid="regenerate-answer-btn" disabled={disabled} onClick={regenerate} title="Gửi lại câu hỏi này và thay câu trả lời hiện tại"><RefreshCw size={13} aria-hidden="true"/><span>Tạo lại</span></button>}
   {!['ERROR','AI_UNAVAILABLE','CANCELLED'].includes(reply.status)&&<AnswerFeedbackControl reply={reply} rating={rating} onRated={onRated}/>}
   {feedback&&<small role="status">{feedback}</small>}
  </div>
 </div>;
}

function DrawerHead({kicker,title,close}:{kicker:string;title:string;close:()=>void}){
 return <div className="drawer-head">
  <div><h2>{title}</h2><p>{kicker}</p></div>
  <button aria-label={`Đóng ${title}`} onClick={close}><X size={18} aria-hidden="true"/></button>
 </div>;
}

function Inspector({target,expanded,setExpanded,close}:{target:InspectTarget;expanded:string|null;setExpanded:(x:string|null)=>void;close:()=>void}){
 const traces=target.reply.tool_calls||[],rounds=target.reply.execution_rounds||[],verification=target.reply.verification,memory=target.reply.working_memory||{},plan=target.reply.execution_plan||[],blocks=target.reply.result_blocks||[];
 const memoryItems=Object.values(memory),traceErrors=traces.filter(trace=>Boolean(trace.error)),effectiveCallIds=new Set(memoryItems.flatMap(item=>item.trace_call_ids.slice(-1)));
 const toolError=memoryItems.some(item=>item.outcome==='errored')||(!memoryItems.length&&traceErrors.some(trace=>!trace.name.startsWith('__'))),toolWarning=memoryItems.some(item=>item.outcome==='empty'||item.outcome==='param_error'||item.attempts>1)||traceErrors.some(trace=>!effectiveCallIds.has(trace.call_id))||(traceErrors.length>0&&!toolError),evidenceError=blocks.some(block=>/error|failed/i.test(block.status)),evidenceWarning=blocks.some(block=>block.assumptions.length>0||block.warnings.length>0||block.missing_data.length>0);
 useEscapeClose(close);
 return <aside className="drawer inspector" role="dialog" aria-modal="true" aria-label="Hồ sơ minh chứng">
  <DrawerHead kicker="Bằng chứng cho câu trả lời đang chọn" title="Hồ sơ minh chứng" close={close}/>
  <div className="inspector-context">
   <b>{target.question}</b>
   <small>{target.reply.request_id} · {rounds.length} vòng thực thi · {traces.length} trace</small>
  </div>
  <div className="inspector-timeline">
   <section className="proof-stage">
    <span className="stage-number">1</span>
    <div className="stage-content">
     <header><div><h3>Kế hoạch</h3><p>Xác định mục tiêu và thứ tự xử lý học vụ.</p></div></header>
     {plan.length?<ol className="plan-list">{plan.map((step,index)=>{const item=step as Record<string,unknown>;return <li key={String(item.id||index)}><b>{String(item.tool||item.id||`Bước ${index+1}`)}</b>{Array.isArray(item.depends_on)&&item.depends_on.length>0&&<small>Sau {item.depends_on.join(', ')}</small>}</li>})}</ol>:<p className="stage-empty">Câu trả lời này không cần kế hoạch nhiều bước.</p>}
    </div>
   </section>
   <section className={`proof-stage ${toolError?'has-error':toolWarning?'has-warning':''}`}>
    <span className="stage-number">2</span>
    <div className="stage-content">
     <header><div><h3>Công cụ</h3><p>Python thực hiện phép tính và truy xuất dữ liệu an toàn.</p></div></header>
     {Object.keys(memory).length>0&&<div className="runtime-memory">{memoryItems.map(item=><span className={`memory-${item.outcome}`} key={item.step_id}>{item.step_id}: {item.outcome}{item.attempts>1?` · ${item.attempts} lần`:''}</span>)}</div>}
     <div className="tools">
      {!traces.length&&<p className="stage-empty">Lượt trả lời này không gọi công cụ.</p>}
      {traces.map((raw,step)=>{
       const id=`${raw.request_id}-${raw.call_id}`,open=expanded===id,isSystem=raw.name.startsWith('__'),traceOutcome=memoryItems.find(item=>item.trace_call_ids.includes(raw.call_id))?.outcome,traceClass=raw.error?(traceOutcome==='errored'||(!memoryItems.length&&!isSystem)?'tool-error':'tool-warning'):'';
       return <article className={traceClass} key={id}>
        <button className="tool-title" aria-expanded={open} onClick={()=>setExpanded(open?null:id)}>
         <span><b>{raw.name}</b><small>{isSystem?'Runtime':'Công cụ học vụ'} · trace {step+1}</small></span>
         <em>{raw.error?'Có lỗi':`${show(raw.duration_ms)} ms`}</em>
        </button>
        {open&&<div className="tool-body">
         <p>{raw.description}</p>
         <Json label="Tham số" value={raw.arguments}/>
         <Json label="Kết quả" value={raw.output}/>
         <details><summary>Schema kỹ thuật</summary><Json label="Input schema" value={raw.input_schema}/><Json label="Output schema" value={raw.output_schema}/></details>
         {Boolean(raw.error)&&<Json label="Lỗi" value={raw.error}/>}
        </div>}
       </article>;
      })}
     </div>
    </div>
   </section>
   <section className={`proof-stage ${evidenceError?'has-error':evidenceWarning?'has-warning':''}`}>
    <span className="stage-number">3</span>
    <div className="stage-content">
     <header><div><h3>Bằng chứng</h3><p>Kết quả công cụ và nguồn truy vết.</p></div></header>
     {blocks.length?<div className="evidence-sources">{blocks.map((block,index)=><article className={/error|failed/i.test(block.status)?'evidence-error':block.warnings.length||block.missing_data.length||block.assumptions.length?'evidence-warning':'evidence-ready'} key={`${block.tool_call_id}-${index}`}>
      <div><b>{block.tool_name}</b><small>{block.status} · {block.provenance.length} nguồn · {block.warnings.length} cảnh báo</small></div>
      <details><summary>Xem bằng chứng</summary><div className="evidence-details">
       {block.provenance.length>0&&<div><b>Nguồn</b><ul>{block.provenance.map(item=><li key={item}>{item}</li>)}</ul></div>}
       {block.assumptions.length>0&&<div><b>Giả định</b><ul>{block.assumptions.map(item=><li key={item}>{item}</li>)}</ul></div>}
       {block.warnings.length>0&&<div><b>Cảnh báo</b><ul>{block.warnings.map(item=><li key={item}>{item}</li>)}</ul></div>}
       {block.missing_data.length>0&&<div><b>Dữ liệu còn thiếu</b><ul>{block.missing_data.map(item=><li key={item}>{item}</li>)}</ul></div>}
       {block.data!==undefined&&<Json label="Dữ liệu" value={block.data}/>}
      </div></details>
     </article>)}</div>:<p className="stage-empty">Không có result block cho lượt trả lời này.</p>}
    </div>
   </section>
   <section className="proof-stage">
    <span className="stage-number">4</span>
    <div className="stage-content">
     <header><div><h3>Xác minh</h3><p>Đối chiếu evidence trước khi tạo câu trả lời.</p></div></header>
     {verification?<div className={`verifier-card ${verification.status.toLowerCase()}`}>
      <div>
       <b>{verification.status}</b>
       <small>{verification.can_finalize?'Đủ điều kiện tổng hợp câu trả lời.':'Chưa đủ điều kiện tổng hợp đầy đủ.'}</small>
       {verification.issues.length>0&&<ul>{verification.issues.map(issue=><li key={issue}>{issue}</li>)}</ul>}
      </div>
     </div>:<p className="stage-empty">Không có bản ghi verifier.</p>}
    </div>
   </section>
  </div>
 </aside>;
}

function Json({label,value}:{label:string;value:unknown}){return <div className="json"><b>{label}</b><pre>{JSON.stringify(value,null,2)}</pre></div>}
