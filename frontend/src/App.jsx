import { useEffect, useMemo, useState } from "react";
import {
  Activity, BrainCircuit, MessageSquare, Network, ScanText, Send, Sparkles,
  BookOpen, Calculator, GraduationCap, Layers3, Gauge, CheckCircle2,
  ChevronRight, Play, RotateCcw, Code2, Database, Bot, Settings, LockKeyhole, Grid3X3, Waves
} from "lucide-react";

const API = "";
const stages = [
  ["User Input", "The learner supplies a sentence or prompt.", "A person types: The cat sat on the mat."],
  ["Input Text", "The raw text is received by the application.", "A string of characters is ready for tokenization."],
  ["Tokenization", "A tokenizer splits text into tokens.", "The educational regex tokenizer returns tokens and a vocabulary."],
  ["Token IDs", "Each token is mapped to an integer in the vocabulary.", "The integer sequence is the model-friendly representation."],
  ["Token Embeddings", "An embedding table maps each token ID to a learned vector.", "A real model looks up vectors in its learned embedding matrix."],
  ["Positional Information", "Position information helps represent token order.", "This lab can calculate original-style sinusoidal positions."],
  ["Transformer Blocks", "Attention and feed-forward layers repeatedly update token representations.", "The attention lab calculates a small numerical self-attention example."],
  ["Output Representations", "The final block produces contextual hidden vectors.", "Each position has a representation influenced by permitted context."],
  ["Linear Output Layer", "A learned projection maps hidden vectors to vocabulary-sized scores.", "The projection is represented conceptually in this educational lab."],
  ["Logits", "Logits are unnormalized scores for possible next tokens.", "A real model produces one score per vocabulary item."],
  ["Softmax", "Softmax converts logits into a probability distribution.", "The Mathematics Lab calculates softmax from your own numbers."],
  ["Next-Token Prediction", "A decoding strategy selects the next token from the distribution.", "Greedy decoding chooses the largest probability; sampling can choose another."],
  ["Text Generation", "The selected token is appended and the model predicts again.", "Autoregressive generation repeats the next-token process."],
  ["Final Output", "Generated tokens are decoded into readable text.", "The final sequence is displayed to the user."]
];
const nav = [
  ["Home", Activity], ["AI Foundations", BookOpen], ["Mathematics Lab", Calculator],
  ["Python Lab", Code2], ["Artificial Intelligence", BrainCircuit],
  ["Machine Learning", Gauge], ["Deep Learning", Layers3], ["Generative AI", Sparkles],
  ["Transformer Lab", Network], ["Positional Encoding", Waves], ["Causal Mask Visualizer", Grid3X3], ["GPT Architecture", BrainCircuit],
  ["Embeddings Lab", ScanText], ["RAG Lab", Database], ["AI Agents Lab", Bot],
  ["AI Tutor", MessageSquare], ["Quizzes and Assessments", GraduationCap],
  ["Learning Progress", CheckCircle2], ["Settings", Settings]
];
const lessons = [
  ["ai-foundations", "What is Artificial Intelligence?", "AI Foundations"],
  ["tokens", "Tokens and token IDs", "Transformer Lab"],
  ["embeddings", "Token embeddings", "Transformer Lab"],
  ["attention", "Scaled dot-product attention", "Transformer Lab"],
  ["causal-mask", "Causal masking", "Transformer Lab"],
  ["softmax", "Softmax and probabilities", "Mathematics Lab"],
  ["gpt", "GPT decoder-only architecture", "GPT Architecture"]
];

async function api(path, options = {}) {
  const response = await fetch(API + path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) }
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "The request failed.");
  return data;
}

function App() {
  const [page, setPage] = useState("Home");
  const [health, setHealth] = useState("Checking");
  const [geminiReady, setGeminiReady] = useState(false);
  const [model, setModel] = useState("");
  const [error, setError] = useState("");
  const [text, setText] = useState("The animal did not cross the road because it was tired.");
  const [tokens, setTokens] = useState(null);
  const [attention, setAttention] = useState(null);
  const [causal, setCausal] = useState(true);
  const [stage, setStage] = useState(0);
  const [maskLength, setMaskLength] = useState(5);
  const [mask, setMask] = useState(null);
  const [positionLength, setPositionLength] = useState(8);
  const [positionDimension, setPositionDimension] = useState(16);
  const [positionData, setPositionData] = useState(null);
  const [mathOperation, setMathOperation] = useState("softmax");
  const [mathValues, setMathValues] = useState("[2, 1, 0.1]");
  const [mathSecond, setMathSecond] = useState("[1, 2, 3]");
  const [mathResult, setMathResult] = useState(null);
  const [messages, setMessages] = useState([]);
  const [message, setMessage] = useState("");
  const [level, setLevel] = useState("beginner");
  const [busy, setBusy] = useState(false);
  const [quiz, setQuiz] = useState([]);
  const [answers, setAnswers] = useState({});
  const [quizResult, setQuizResult] = useState(null);
  const [progress, setProgress] = useState({ items: [], completed_count: 0, tracked_count: 0 });

  useEffect(() => {
    api("/api/system/status").then(d => {
      setHealth("Online"); setGeminiReady(Boolean(d.gemini_configured)); setModel(d.model || "");
    }).catch(() => setHealth("Offline"));
    api("/api/progress").then(setProgress).catch(() => {});
    api("/api/quiz").then(d => setQuiz(d.questions || [])).catch(() => {});
  }, []);

  const completedIds = useMemo(() => new Set(progress.items.filter(x => x.completed).map(x => x.lesson_id)), [progress]);
  const progressPercent = Math.round((lessons.filter(x => completedIds.has(x[0])).length / lessons.length) * 100);

  function navigate(name) { setPage(name); setError(""); }
  async function runTokenizer() {
    try { setError(""); const d = await api("/api/tokenize", { method: "POST", body: JSON.stringify({ text }) }); setTokens(d); }
    catch (e) { setError(e.message); }
  }
  async function runAttention() {
    try { setError(""); const d = await api("/api/attention", { method: "POST", body: JSON.stringify({ text, causal }) }); setAttention(d); }
    catch (e) { setError(e.message); }
  }
  async function runMath() {
    try {
      setError(""); setMathResult(null);
      const values = JSON.parse(mathValues);
      const second = ["dot", "cosine", "matmul"].includes(mathOperation) ? JSON.parse(mathSecond) : null;
      const d = await api("/api/math", { method: "POST", body: JSON.stringify({ operation: mathOperation, values, second }) });
      setMathResult(d);
    } catch (e) { setError(e.message || "Enter valid JSON arrays."); }
  }
  async function runMask() {
    try { setError(""); setMask(await api("/api/causal-mask", { method: "POST", body: JSON.stringify({ sequence_length: Number(maskLength) }) })); }
    catch (e) { setError(e.message); }
  }
  async function runPositions() {
    try {
      setError("");
      const data = await api("/api/positional-encoding", { method: "POST", body: JSON.stringify({ sequence_length: Number(positionLength), dimension: Number(positionDimension) }) });
      setPositionData(data);
    } catch (e) { setError(e.message); }
  }
  async function markLesson(id, completed) {
    try {
      await api("/api/progress", { method: "POST", body: JSON.stringify({ lesson_id: id, completed }) });
      setProgress(await api("/api/progress"));
    } catch (e) { setError(e.message); }
  }
  async function sendMessage(e) {
    e.preventDefault();
    const value = message.trim();
    if (!value || busy) return;
    const next = [...messages, { role: "user", content: value }];
    setMessages(next); setMessage(""); setBusy(true); setError("");
    try {
      const d = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: value, history: messages, level }) });
      setMessages([...next, { role: "assistant", content: d.reply }]);
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  function submitQuiz() {
    if (!quiz.length) return;
    let score = 0;
    quiz.forEach(q => { if (Number(answers[q.id]) === q.answer) score += 1; });
    setQuizResult({ score, total: quiz.length });
  }

  const currentStage = stages[stage];
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><BrainCircuit size={23}/></div><div><b>TRANSFORMER</b><span>GPT AI STUDIO</span></div></div>
        <div className="side-label">LEARNING WORKSPACE</div>
        <nav>{nav.map(([name, Icon]) => <button key={name} className={page === name ? "nav-link active" : "nav-link"} onClick={() => navigate(name)}><Icon size={16}/><span>{name}</span>{["Python Lab","Artificial Intelligence","Machine Learning","Deep Learning","Generative AI","Embeddings Lab","RAG Lab","AI Agents Lab"].includes(name) && <i className="soon-dot"/>}</button>)}</nav>
        <div className="side-bottom"><span className={health === "Online" ? "status-dot" : "status-dot off"}/><span>Backend {health}</span><p>Learn it. Calculate it. Understand it.</p></div>
      </aside>
      <main className="main-area">
        <header className="topbar"><div><span>AI STUDIO</span><b>/</b>{page}</div><div className="top-meta"><span className="connection"><i className={health === "Online" ? "status-dot" : "status-dot off"}/>{health}</span><span className="avatar">T</span></div></header>
        <div className="page-content">
          {error && <div className="error-banner" role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}

          {page === "Home" && <Home progressPercent={progressPercent} geminiReady={geminiReady} navigate={navigate} completed={completedIds.size}/>}
          {page === "Transformer Lab" && <section>
            <div className="page-heading"><div><span className="eyebrow">14-STAGE CONNECTED PIPELINE</span><h1>Transformer Lab</h1><p>Follow how input text moves through a Transformer. Select any stage to learn its role.</p></div><span className="pill">EDUCATIONAL MODEL</span></div>
            <div className="pipeline-layout">
              <div className="stage-list">{stages.map((s,i)=><button key={s[0]} className={stage===i?"stage-button selected":"stage-button"} onClick={()=>setStage(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{s[0]}</b>{stage===i&&<ChevronRight size={16}/>}</button>)}</div>
              <div className="panel stage-detail"><span className="eyebrow">STAGE {String(stage+1).padStart(2,"0")} / 14</span><h2>{currentStage[0]}</h2><p className="lead">{currentStage[1]}</p><div className="detail-block"><b>Example / output</b><p>{currentStage[2]}</p></div>
                <div className="detail-block"><b>How this fits into the pipeline</b><p>{stage===0?"The user supplies the original prompt.":stage===13?"The generated token sequence is decoded into readable text.":"This stage transforms or passes information to the next stage. It is part of one connected processing journey, not an isolated operation."}</p></div>
                <div className="stage-controls"><button className="secondary" disabled={stage===0} onClick={()=>setStage(s=>s-1)}>Previous</button><button className="primary" disabled={stage===13} onClick={()=>setStage(s=>s+1)}>Next stage <ChevronRight size={15}/></button></div>
                <p className="disclaimer">This is a learning pipeline. Numerical attention and tokenizer demonstrations are real calculations, but the application does not contain trained GPT weights.</p>
              </div>
            </div>
            <div className="panel sub-panel"><div className="panel-heading"><div><span className="eyebrow">TRY YOUR OWN INPUT</span><h2>Explore the first stages</h2></div></div><textarea value={text} onChange={e=>setText(e.target.value)} rows={2}/><div className="actions"><button className="primary" onClick={()=>{runTokenizer();setStage(2);}}>Tokenize input</button><button className="secondary" onClick={()=>{setText("The quick brown fox learns language.");setTokens(null);setAttention(null);}}>Reset example</button></div>{tokens&&<TokenOutput data={tokens}/>}</div>
          </section>}

          {page === "Mathematics Lab" && <section><PageHeading eyebrow="REAL NUMERICAL CALCULATIONS" title="Mathematics Lab" desc="Enter numbers and calculate actual results using NumPy on the backend."/><div className="panel lab-panel"><label>Operation<select value={mathOperation} onChange={e=>{setMathOperation(e.target.value);setMathResult(null);}}><option value="softmax">Softmax</option><option value="dot">Dot product</option><option value="cosine">Cosine similarity</option><option value="transpose">Matrix transpose</option><option value="matmul">Matrix multiplication</option></select></label><label>Input values (JSON array)<textarea rows={3} value={mathValues} onChange={e=>setMathValues(e.target.value)}/></label>{["dot","cosine","matmul"].includes(mathOperation)&&<label>Second vector / matrix (JSON array)<textarea rows={3} value={mathSecond} onChange={e=>setMathSecond(e.target.value)}/></label>}<button className="primary" onClick={runMath}>Calculate <Calculator size={15}/></button>{mathResult&&<div className="result-card"><span className="eyebrow">CALCULATION RESULT</span><h3>{mathResult.formula}</h3><p>Input shape: {JSON.stringify(mathResult.input_shape)}</p><pre>{JSON.stringify(mathResult.result,null,2)}</pre><p className="muted">The result was computed by the backend, not loaded from a fixed example.</p></div>}</div></section>}

          {page === "Tokenizer Lab" && <section><PageHeading eyebrow="TEXT TO TOKEN IDS" title="Tokenizer Lab" desc="Inspect tokens, token IDs and the vocabulary created for your input."/><div className="panel lab-panel"><label>Input text<textarea value={text} onChange={e=>setText(e.target.value)} rows={3}/></label><div className="actions"><button className="primary" onClick={runTokenizer}>Run tokenizer <Play size={14}/></button><button className="secondary" onClick={()=>{setText("Transformers learn relationships between tokens.");setTokens(null);}}>Reset <RotateCcw size={14}/></button></div>{tokens&&<TokenOutput data={tokens}/>}<p className="disclaimer">Accuracy note: this is a transparent regex tokenizer for teaching. It is not GPT's BPE tokenizer and does not reproduce GPT token IDs.</p></div></section>}

          {page === "Attention Visualizer" && <section><PageHeading eyebrow="Q K V → SCORES → SOFTMAX → OUTPUT" title="Self-Attention Visualizer" desc="Calculate scaled dot-product attention with seeded illustrative projection weights."/><div className="panel lab-panel"><label>Input text<textarea value={text} onChange={e=>setText(e.target.value)} rows={2}/></label><label className="check-label"><input type="checkbox" checked={causal} onChange={e=>setCausal(e.target.checked)}/> Apply causal mask (block future tokens)</label><button className="primary" onClick={runAttention}>Calculate attention</button>{attention&&<><p className="disclaimer">{attention.explanation}</p><Matrix title="Attention weights" tokens={attention.tokens} values={attention.attention_matrix}/><Matrix title="Scaled attention scores" tokens={attention.tokens} values={attention.scores}/><h3>Output representation</h3><pre>{JSON.stringify(attention.output,null,2)}</pre></>}</div></section>}

          {page === "Positional Encoding" && <section><PageHeading eyebrow="POSITION + CHANNEL HEATMAP" title="Positional Encoding Visualizer" desc="Explore the original Transformer sinusoidal position formula. Each row is a token position; each column is an embedding dimension."/><div className="panel lab-panel visualizer-panel"><div className="visualizer-controls"><label>Sequence length <input type="number" min="1" max="64" value={positionLength} onChange={e=>setPositionLength(e.target.value)}/></label><label>Embedding dimensions <input type="number" min="2" max="128" step="2" value={positionDimension} onChange={e=>setPositionDimension(e.target.value)}/></label><button className="primary" onClick={runPositions}>Generate heatmap <Waves size={15}/></button></div>{positionData&&<><div className="visualizer-legend"><span>−1 · negative</span><span>0 · neutral</span><span>+1 · positive</span></div><div className="heatmap-scroll"><div className="heatmap-grid" style={{gridTemplateColumns:`72px repeat(${positionData.dimension}, minmax(34px, 1fr))`}}><b className="heatmap-corner">Position</b>{positionData.encoding[0].map((_,i)=><b className="heatmap-head" key={i}>d{i}</b>)}{positionData.encoding.map((row,i)=><React.Fragment key={i}><b className="heatmap-rowhead">p{i}</b>{row.map((value,j)=><span key={j} className="heat-cell" title={`position ${i}, dimension ${j}: ${value}`} style={{background:`hsl(${value>=0?258:14} 70% ${92-Math.abs(value)*48}%)`,color:Math.abs(value)>.55?"#fff":"#37304f"}}>{Number(value).toFixed(2)}</span>)}</React.Fragment>)}</div></div><p className="disclaimer">{positionData.note} Values are calculated by the backend API.</p><div className="formula-note"><b>Formula intuition</b><code>PE(pos, 2i) = sin(pos / 10000^(2i/d))</code><code>PE(pos, 2i+1) = cos(pos / 10000^(2i/d))</code><p>Even dimensions use sine; odd dimensions use cosine. The wavelength changes across dimensions so the model can represent both nearby and distant positions.</p></div></>}</div></section>}

          {page === "Causal Mask Visualizer" && <section><PageHeading eyebrow="AUTOREGRESSIVE ATTENTION RULE" title="Causal Mask Visualizer" desc="See which token positions can attend to which other positions in decoder-only GPT."/><div className="panel lab-panel visualizer-panel"><div className="visualizer-controls"><label>Sequence length <input type="number" min="1" max="64" value={maskLength} onChange={e=>setMaskLength(e.target.value)}/></label><button className="primary" onClick={runMask}>Build attention mask <Grid3X3 size={15}/></button></div>{mask&&<><div className="mask-legend"><span><i className="mask-allowed"/> Allowed: current or previous token</span><span><i className="mask-blocked"/> Blocked: future token</span></div><div className="mask-scroll"><div className="mask-grid" style={{gridTemplateColumns:`76px repeat(${mask.sequence_length}, minmax(38px, 1fr))`}}><b className="mask-axis">Query ↓ / Key →</b>{mask.mask[0].map((_,i)=><b className="mask-axis" key={i}>K{i}</b>)}{mask.mask.map((row,i)=><React.Fragment key={i}><b className="mask-axis">Q{i}</b>{row.map((allowed,j)=><span key={j} className={allowed?"mask-cell allowed":"mask-cell blocked"} title={`Query ${i}, key ${j}: ${allowed?"allowed":"blocked"}`}>{allowed?"✓":"×"}</span>)}</React.Fragment>)}</div></div><p className="disclaimer">A 1 means attention is allowed; a 0 means the future position is hidden. This is the exact lower-triangular mask returned by the backend.</p></>}</div></section>}

          {page === "GPT Architecture" && <section><PageHeading eyebrow="COMPARE THE THREE MAIN FAMILIES" title="GPT & Transformer Architectures" desc="Understand how information flows through encoder-only, decoder-only and encoder-decoder models."/><div className="architecture-grid"><Architecture title="BERT" kind="Encoder-only" desc="Uses bidirectional self-attention to build contextual representations. Commonly used for language understanding tasks." flow="Input → Embeddings → Bidirectional Encoder → Contextual representations"/><Architecture title="GPT" kind="Decoder-only" desc="Uses causal self-attention. It predicts the next token autoregressively and is widely used for text generation." flow="Input → Embeddings → Masked Decoder Blocks → Vocabulary logits → Next token"/><Architecture title="Original Transformer / T5" kind="Encoder-decoder" desc="The encoder processes source information. The decoder uses causal self-attention and cross-attention to generate an output sequence." flow="Source → Encoder → Encoder states → Decoder + Cross-attention → Output"/></div></section>}

          {page === "AI Tutor" && <section><PageHeading eyebrow="GEMINI-POWERED PROFESSOR" title="AI Learning Tutor" desc="Ask your actual question. The tutor uses the configured Gemini backend and recent conversation context."/><div className="panel tutor-panel"><div className="tutor-status"><span className={geminiReady?"pill success":"pill"}>{geminiReady?"API KEY CONFIGURED":"API KEY REQUIRED"}</span><span className="muted">{model}</span></div><label>Learning level<select value={level} onChange={e=>setLevel(e.target.value)}><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></select></label><div className="chat-history">{messages.length===0&&<div className="empty-state"><Sparkles size={25}/><h3>What would you like to understand?</h3><p>For example: Explain Query, Key and Value using a simple sentence.</p></div>}{messages.map((m,i)=><div className={"chat-bubble "+m.role} key={i}><b>{m.role==="user"?"YOU":"AI TUTOR"}</b><p>{m.content}</p></div>)}{busy&&<div className="chat-bubble assistant"><b>AI TUTOR</b><p>Thinking…</p></div>}</div><form className="chat-input" onSubmit={sendMessage}><input value={message} onChange={e=>setMessage(e.target.value)} placeholder="Ask your AI/ML question…" disabled={busy}/><button className="primary" disabled={busy||!message.trim()}><Send size={16}/></button></form><p className="disclaimer">Your Gemini API key remains on the backend. API access and quotas depend on Google's current account terms.</p></div></section>}

          {page === "Quizzes and Assessments" && <section><PageHeading eyebrow="CHECK YOUR UNDERSTANDING" title="Quizzes & Assessments" desc="Answer these Transformer foundation questions and submit to see your score and explanations."/><div className="panel quiz-panel">{quiz.map((q,i)=><div className="question" key={q.id}><b>{i+1}. {q.question}</b>{q.options.map((o,j)=><label className="option" key={j}><input type="radio" name={q.id} checked={Number(answers[q.id])===j} onChange={()=>{setAnswers(a=>({...a,[q.id]:j}));setQuizResult(null);}}/>{o}</label>)}{quizResult&&<p className={Number(answers[q.id])===q.answer?"correct":"incorrect"}>{Number(answers[q.id])===q.answer?"Correct. ":"Not quite. "} {q.explanation}</p>}</div>)}<div className="actions"><button className="primary" onClick={submitQuiz}>Submit answers</button><button className="secondary" onClick={()=>{setAnswers({});setQuizResult(null);}}>Retry</button></div>{quizResult&&<h3 className="score">Your score: {quizResult.score} / {quizResult.total}</h3>}</div></section>}

          {page === "Learning Progress" && <section><PageHeading eyebrow="SAVED IN THIS PROJECT" title="Learning Progress" desc="Completion is saved in the backend SQLite database on the machine running the API."/><div className="panel progress-panel"><div className="progress-top"><strong>{progressPercent}%</strong><span>{lessons.filter(x=>completedIds.has(x[0])).length} of {lessons.length} tracked lessons completed</span></div><div className="progress-track"><i style={{width:progressPercent+"%"}}/></div>{lessons.map(([id,title,area])=><label className="progress-row" key={id}><span><b>{title}</b><small>{area}</small></span><input type="checkbox" checked={completedIds.has(id)} onChange={e=>markLesson(id,e.target.checked)}/></label>)}</div></section>}

          {page === "Settings" && <section><PageHeading eyebrow="APPLICATION STATUS" title="Settings" desc="Check backend connectivity and configure the tutor securely."/><div className="panel settings-panel"><div className="setting-row"><span>Backend status</span><b>{health}</b></div><div className="setting-row"><span>Gemini API</span><b>{geminiReady?"Configured":"Not configured"}</b></div><div className="setting-row"><span>Configured model</span><b>{model||"Unavailable"}</b></div><div className="setting-row"><span>Progress storage</span><b>SQLite on backend</b></div><p className="disclaimer"><LockKeyhole size={14}/> Add GEMINI_API_KEY only to the private backend .env file. Never place it in frontend source code or commit it to GitHub.</p></div></section>}

          {page==="Python Lab"&&<ComingSoon title="Python Lab" reason="A secure isolated execution sandbox is not configured in this repository. Running arbitrary Python inside the FastAPI process would be unsafe, so this module is intentionally not presented as working."/>}
          {["AI Foundations","Artificial Intelligence","Machine Learning","Deep Learning","Generative AI","Embeddings Lab","RAG Lab","AI Agents Lab"].includes(page)&&<ComingSoon title={page} reason="This module is planned in the learning roadmap but its interactive lessons and experiments have not yet been implemented. It is intentionally marked incomplete rather than showing fake functionality."/>}
          <footer>TRANSFORMER GPT AI STUDIO <span>Educational calculations • Not a pretrained GPT model</span></footer>
        </div>
      </main>
    </div>
  );
}

function Home({progressPercent,geminiReady,navigate,completed}) {
  return <><section className="hero"><div className="hero-copy"><span className="eyebrow"><Sparkles size={13}/> YOUR AI / ML CLASSROOM</span><h1>Understand the<br/>technology behind <em>GPT.</em></h1><p>Learn the foundations, inspect Transformer internals, calculate attention and ask an AI tutor to explain difficult concepts.</p><button className="primary" onClick={()=>navigate("Transformer Lab")}>Explore Transformer Lab <ChevronRight size={16}/></button></div><div className="hero-graphic"><div className="hero-orbit"/><div className="hero-core"><BrainCircuit size={58}/></div><span className="float-tag tag-a">TOKENS</span><span className="float-tag tag-b">ATTENTION</span><span className="float-tag tag-c">GPT</span></div></section><div className="dashboard-row"><div className="panel progress-widget"><span className="eyebrow">YOUR LEARNING</span><h2>{progressPercent}% completed</h2><div className="progress-track"><i style={{width:progressPercent+"%"}}/></div><p>{completed} tracked lessons completed</p><button className="text-button" onClick={()=>navigate("Learning Progress")}>View progress →</button></div><div className="panel tutor-widget"><span className="eyebrow">AI TUTOR</span><h2>{geminiReady?"Ready to teach":"Setup required"}</h2><p>{geminiReady?"Ask questions and explore concepts with your configured Gemini tutor.":"Configure GEMINI_API_KEY in the backend .env file to enable live tutoring."}</p><button className="text-button" onClick={()=>navigate("AI Tutor")}>Open AI Tutor →</button></div></div><div className="section-title"><div><span className="eyebrow">START EXPLORING</span><h2>Learning laboratories</h2></div></div><div className="home-grid"><HomeCard icon={Network} title="Transformer Lab" desc="Explore the 14-stage processing pipeline." onClick={()=>navigate("Transformer Lab")}/><HomeCard icon={Calculator} title="Mathematics Lab" desc="Calculate softmax, dot products and matrix operations." onClick={()=>navigate("Mathematics Lab")}/><HomeCard icon={ScanText} title="Tokenizer Lab" desc="Convert your text into tokens and token IDs." onClick={()=>navigate("Tokenizer Lab")}/><HomeCard icon={Activity} title="Attention Visualizer" desc="Inspect Q, K, V, scores, weights and outputs." onClick={()=>navigate("Attention Visualizer")}/><HomeCard icon={Waves} title="Positional Encoding" desc="Explore sine/cosine position vectors as a heatmap." onClick={()=>navigate("Positional Encoding")}/><HomeCard icon={Grid3X3} title="Causal Mask" desc="Visualize which future tokens GPT is prevented from seeing." onClick={()=>navigate("Causal Mask Visualizer")}/><HomeCard icon={GraduationCap} title="Quizzes" desc="Test your understanding with evaluated questions." onClick={()=>navigate("Quizzes and Assessments")}/><HomeCard icon={MessageSquare} title="AI Tutor" desc="Ask a question and get a contextual explanation." onClick={()=>navigate("AI Tutor")}/></div></>;
}
function HomeCard({icon:Icon,title,desc,onClick}){return <button className="home-card" onClick={onClick}><span className="home-icon"><Icon size={20}/></span><h3>{title}</h3><p>{desc}</p><span className="card-link">Open module ↗</span></button>}
function PageHeading({eyebrow,title,desc}){return <div className="page-heading"><div><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{desc}</p></div></div>}
function TokenOutput({data}){return <div className="result-section"><div className="result-head"><h3>Token output</h3><span className="pill">{data.token_count} tokens</span></div><div className="token-row">{data.tokens.map((t,i)=><span className="token-chip" key={i}><small>{data.token_ids[i]}</small>{t}</span>)}</div><h3>Vocabulary map</h3><pre>{JSON.stringify(data.vocabulary,null,2)}</pre><p className="disclaimer">{data.note}</p></div>}
function Matrix({title,tokens,values}){return <div className="matrix-section"><h3>{title}</h3><div className="table-scroll"><table><thead><tr><th>Q / K</th>{tokens.map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>{values.map((row,i)=><tr key={i}><th>{tokens[i]}</th>{row.map((v,j)=><td key={j} style={{background:"rgba(48,174,231,"+Math.max(.06,Math.min(.8,Math.abs(v)))+")"}}>{Number(v).toFixed(3)}</td>)}</tr>)}</tbody></table></div></div>}
function Architecture({title,kind,desc,flow}){return <article className="architecture-card"><span className="pill">{kind}</span><h2>{title}</h2><p>{desc}</p><div className="flow-text">{flow}</div></article>}
function ComingSoon({title,reason}){return <section><PageHeading eyebrow="ROADMAP MODULE" title={title} desc="This module is not yet implemented."/><div className="panel coming-panel"><span className="pill warning">NOT IMPLEMENTED</span><h2>Coming in a later phase</h2><p>{reason}</p><p className="disclaimer">No placeholder controls are shown as functional.</p></div></section>}

export default App;
