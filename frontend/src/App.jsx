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
  ["Machine Learning", Gauge], ["Deep Learning", Layers3], ["Generative AI", Sparkles], ["Diffusion Lab", Waves], ["GAN Lab", Layers3],
  ["Transformer Lab", Network], ["Tokenizer Lab", ScanText], ["Attention Visualizer", Activity], ["Causal Mask Lab", Grid3X3], ["Positional Encoding Lab", Waves], ["GPT Architecture", BrainCircuit], ["Architecture Visualizer", Network],
  ["Embeddings Lab", ScanText], ["RAG Lab", Database], ["AI Agents Lab", Bot],
  ["AI Tutor", MessageSquare], ["Quizzes and Assessments", GraduationCap],
  ["Learning Progress", CheckCircle2], ["Settings", Settings]
];
const lessons = [
  ["ai-foundations", "What is Artificial Intelligence?", "AI Foundations"],
  ["ai-vs-ml", "AI, Machine Learning and Deep Learning", "AI Foundations"],
  ["ml-types", "Supervised, unsupervised and reinforcement learning", "AI Foundations"],
  ["ml-workflow", "The machine learning workflow", "AI Foundations"],
  ["evaluation", "Model evaluation and generalization", "AI Foundations"],
  ["responsible-ai", "Responsible and trustworthy AI", "AI Foundations"],
  ["tokens", "Tokens and token IDs", "Transformer Lab"],
  ["embeddings", "Token embeddings", "Transformer Lab"],
  ["attention", "Scaled dot-product attention", "Transformer Lab"],
  ["causal-mask", "Causal masking", "Transformer Lab"],
  ["softmax", "Softmax and probabilities", "Mathematics Lab"],
  ["gpt", "GPT decoder-only architecture", "GPT Architecture"],
  ["deep-learning-xor", "Train a neural network on XOR", "Deep Learning"],
  ["deep-learning-cnn", "Train a convolutional neural network", "Deep Learning"],
  ["deep-learning-rnn", "Train a recurrent neural network", "Deep Learning"],
  ["deep-learning-lstm", "Train a long short-term memory network", "Deep Learning"],
  ["deep-learning-gru", "Train a gated recurrent unit network", "Deep Learning"],
  ["diffusion-forward", "Explore the diffusion forward noising process", "Generative AI"],
  ["diffusion-denoiser", "Train a toy diffusion denoiser", "Generative AI"],
  ["gan-toy", "Train a toy generative adversarial network", "Generative AI"],
  ["deep-learning-autoencoder", "Train an autoencoder", "Deep Learning"],
  ["embeddings-ppmi", "Build word embeddings from a corpus", "Embeddings Lab"],
  ["generative-decoding", "Autoregressive generation and sampling", "Generative AI"],
  ["rag-retrieval", "Retrieve relevant context for RAG", "RAG Lab"],
  ["agents-tool-calling", "Plan, call and verify a tool", "AI Agents Lab"],
  ["python-foundations", "Python fundamentals and data structures", "Python Lab"],
  ["ml-kmeans", "Explore K-means clustering", "Machine Learning"],
  ["ml-logistic", "Train binary logistic regression", "Machine Learning"],
  ["ai-search", "Search and state-space exploration", "Artificial Intelligence"],
  ["ai-knowledge", "Knowledge representation", "Artificial Intelligence"],
  ["ai-reasoning", "Logic and reasoning", "Artificial Intelligence"],
  ["ai-planning", "Planning and decision making", "Artificial Intelligence"],
  ["ai-perception", "Perception and natural language", "Artificial Intelligence"],
  ["ai-limits", "AI evaluation and limitations", "Artificial Intelligence"]
];

async function api(path, options = {}) {
  const response = await fetch(API + path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(sessionStorage.getItem("studio_token") ? { Authorization: `Bearer ${sessionStorage.getItem("studio_token")}` } : {}), ...(options.headers || {}) }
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
  const [bpeVocabSize, setBpeVocabSize] = useState(300);
  const [bpeResult, setBpeResult] = useState(null);
  const [attention, setAttention] = useState(null);
  const [selectedQuery, setSelectedQuery] = useState(0);
  const [causal, setCausal] = useState(true);
  const [stage, setStage] = useState(0);
  const [maskLength, setMaskLength] = useState(5);
  const [mask, setMask] = useState(null);
  const [positionLength, setPositionLength] = useState(6);
  const [positionDimension, setPositionDimension] = useState(8);
  const [positionResult, setPositionResult] = useState(null);
  const [mathOperation, setMathOperation] = useState("softmax");
  const [mathValues, setMathValues] = useState("[2, 1, 0.1]");
  const [mathSecond, setMathSecond] = useState("[1, 2, 3]");
  const [mathResult, setMathResult] = useState(null);
  const [regressionX, setRegressionX] = useState("[1, 2, 3, 4, 5]");
  const [regressionY, setRegressionY] = useState("[2, 4, 5, 4, 5]");
  const [regressionResult, setRegressionResult] = useState(null);
  const [clusterPoints, setClusterPoints] = useState("[[1, 1], [1.5, 2], [2, 1], [8, 8], [8.5, 9], [9, 8], [4, 7], [4.5, 7.5]]");
  const [clusterK, setClusterK] = useState(3);
  const [clusterIterations, setClusterIterations] = useState(50);
  const [clusterResult, setClusterResult] = useState(null);
  const [classificationFeatures, setClassificationFeatures] = useState("[[0, 0], [0, 1], [1, 0], [1, 1], [2, 1], [1, 2], [3, 3], [3, 4]]");
  const [classificationLabels, setClassificationLabels] = useState("[0, 0, 0, 0, 1, 1, 1, 1]");
  const [classificationEpochs, setClassificationEpochs] = useState(3000);
  const [classificationResult, setClassificationResult] = useState(null);
  const [xorEpochs, setXorEpochs] = useState(3000);
  const [xorLearningRate, setXorLearningRate] = useState(0.8);
  const [xorResult, setXorResult] = useState(null);
  const [embeddingText, setEmbeddingText] = useState("cat likes milk cat likes fish dog likes milk dog likes fish kitten likes milk puppy likes fish");
  const [embeddingWindow, setEmbeddingWindow] = useState(2);
  const [embeddingDimension, setEmbeddingDimension] = useState(8);
  const [embeddingFocus, setEmbeddingFocus] = useState("cat");
  const [embeddingResult, setEmbeddingResult] = useState(null);
  const [generationCorpus, setGenerationCorpus] = useState("the cat sat on the mat the cat ate fish the dog sat on the rug the dog ate food the bird sat in the tree the bird ate seeds");
  const [generationPrompt, setGenerationPrompt] = useState("the cat");
  const [generationTokens, setGenerationTokens] = useState(20);
  const [generationTemperature, setGenerationTemperature] = useState(1);
  const [generationTopK, setGenerationTopK] = useState(5);
  const [generationTopP, setGenerationTopP] = useState(0.9);
  const [generationResult, setGenerationResult] = useState(null);
  const [tinyGptSteps, setTinyGptSteps] = useState(200);
  const [tinyGptResult, setTinyGptResult] = useState(null);
  const [ragDocuments, setRagDocuments] = useState(`Transformers use self-attention to build contextual token representations. Query, key and value matrices are computed from input representations.
Retrieval augmented generation combines a retriever with a language model. The retriever searches a knowledge collection and returns relevant text chunks.
A RAG pipeline commonly splits documents into chunks, creates embeddings, retrieves relevant passages, and supplies them as context to a generator.`);
  const [ragQuery, setRagQuery] = useState("How does retrieval augmented generation work?");
  const [ragChunkSize, setRagChunkSize] = useState(40);
  const [ragTopK, setRagTopK] = useState(3);
  const [ragResult, setRagResult] = useState(null);
  const [semanticRagResult, setSemanticRagResult] = useState(null);
  const [agentTask, setAgentTask] = useState("Calculate 25 * 4 + 10 and verify the result.");
  const [agentTool, setAgentTool] = useState("auto");
  const [agentExpression, setAgentExpression] = useState("25 * 4 + 10");
  const [agentText, setAgentText] = useState("AI agents observe a task, choose a tool, execute an action and verify the result.");
  const [agentDocuments, setAgentDocuments] = useState("Self-attention lets each token build a contextual representation from other tokens.\nA retrieval system finds relevant passages in a knowledge collection and supplies them to a language model.");
  const [agentQuery, setAgentQuery] = useState("What does self-attention do?");
  const [agentResult, setAgentResult] = useState(null);
  const [messages, setMessages] = useState([]);
  const [message, setMessage] = useState("");
  const [level, setLevel] = useState("beginner");
  const [busy, setBusy] = useState(false);
  const [quiz, setQuiz] = useState([]);
  const [answers, setAnswers] = useState({});
  const [quizResult, setQuizResult] = useState(null);
  const [progress, setProgress] = useState({ items: [], completed_count: 0, tracked_count: 0 });
  const [account, setAccount] = useState(null);
  const [authMode, setAuthMode] = useState("login");
  const [authUsername, setAuthUsername] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);

  useEffect(() => {
    api("/api/system/status").then(d => {
      setHealth("Online"); setGeminiReady(Boolean(d.gemini_configured)); setModel(d.model || "");
    }).catch(() => setHealth("Offline"));
    api("/api/auth/me").then(d => setAccount(d.user || null)).catch(() => {});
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
  async function runBpe() {
    try {
      setError(""); setBpeResult(null);
      const result = await api("/api/tokenize/bpe", {
        method: "POST",
        body: JSON.stringify({ text, vocab_size: Number(bpeVocabSize) })
      });
      setBpeResult(result); await markLesson("tokens-bpe", true);
    } catch (e) { setError(e.message); }
  }
  async function runAttention() {
    try { setError(""); const d = await api("/api/attention", { method: "POST", body: JSON.stringify({ text, causal }) }); setAttention(d); setSelectedQuery(0); }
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
  async function runClassification() {
    try { setError(""); setClassificationResult(null); const features = JSON.parse(classificationFeatures), labels = JSON.parse(classificationLabels); if (!Array.isArray(features) || !Array.isArray(labels)) throw new Error("Enter features and labels as JSON arrays."); const result = await api("/api/ml/logistic-regression", { method: "POST", body: JSON.stringify({ features, labels, epochs: Number(classificationEpochs), learning_rate: 0.3 }) }); setClassificationResult(result); await markLesson("ml-logistic", true); }
    catch (e) { setError(e.message || "Enter valid classification data."); }
  }
  async function runKMeans() {
    try { setError(""); setClusterResult(null); const points = JSON.parse(clusterPoints); if (!Array.isArray(points)) throw new Error("Enter points as a JSON array of [x, y] pairs."); const result = await api("/api/ml/kmeans", { method: "POST", body: JSON.stringify({ points, k: Number(clusterK), max_iterations: Number(clusterIterations) }) }); setClusterResult(result); await markLesson("ml-kmeans", true); }
    catch (e) { setError(e.message || "Enter valid point coordinates."); }
  }
  async function runRegression() {
    try {
      setError(""); setRegressionResult(null);
      const x = JSON.parse(regressionX), y = JSON.parse(regressionY);
      if (!Array.isArray(x) || !Array.isArray(y)) throw new Error("Enter x and y as JSON number arrays.");
      const result = await api("/api/ml/linear-regression", { method: "POST", body: JSON.stringify({ x, y }) });
      setRegressionResult({ ...result, x, y });
    } catch (e) { setError(e.message || "Enter valid JSON arrays."); }
  }
  async function runAgent() {
    try { setError(""); setAgentResult(null); const result = await api("/api/agents/run", { method: "POST", body: JSON.stringify({ task: agentTask, tool: agentTool, expression: agentExpression, text: agentText, documents: agentDocuments, query: agentQuery }) }); setAgentResult(result); await markLesson("agents-tool-calling", true); }
    catch (e) { setError(e.message); }
  }
  async function runRag() {
    try { setError(""); setRagResult(null); const result = await api("/api/rag/retrieve", { method: "POST", body: JSON.stringify({ documents: ragDocuments, query: ragQuery, chunk_size: Number(ragChunkSize), top_k: Number(ragTopK) }) }); setRagResult(result); await markLesson("rag-retrieval", true); }
    catch (e) { setError(e.message); }
  }
  async function runSemanticRag() {
    try {
      setError(""); setSemanticRagResult(null);
      const result = await api("/api/rag/semantic", {
        method: "POST",
        body: JSON.stringify({ documents: ragDocuments, query: ragQuery, chunk_size: Number(ragChunkSize), top_k: Number(ragTopK) })
      });
      setSemanticRagResult(result); await markLesson("rag-semantic-answer", true);
    } catch (e) { setError(e.message); }
  }
  async function runGeneration() {
    try { setError(""); setGenerationResult(null); const result = await api("/api/generative/bigram", { method: "POST", body: JSON.stringify({ corpus: generationCorpus, prompt: generationPrompt, max_tokens: Number(generationTokens), temperature: Number(generationTemperature), top_k: Number(generationTopK), top_p: Number(generationTopP), seed: 42 }) }); setGenerationResult(result); await markLesson("generative-decoding", true); }
    catch (e) { setError(e.message); }
  }
  async function runTinyGPT() {
    try {
      setError(""); setTinyGptResult(null);
      const result = await api("/api/generative/tiny-gpt", {
        method: "POST",
        body: JSON.stringify({
          corpus: generationCorpus, prompt: generationPrompt,
          training_steps: Number(tinyGptSteps), context_length: 16,
          dimension: 16, hidden_size: 32, max_new_tokens: Number(generationTokens),
          temperature: Number(generationTemperature), top_k: Number(generationTopK), seed: 42
        })
      });
      setTinyGptResult(result); await markLesson("tiny-gpt-train", true);
    } catch (e) { setError(e.message); }
  }
  async function runEmbeddings() {
    try { setError(""); setEmbeddingResult(null); const result = await api("/api/embeddings/ppmi", { method: "POST", body: JSON.stringify({ text: embeddingText, window_size: Number(embeddingWindow), dimension: Number(embeddingDimension), focus_word: embeddingFocus }) }); setEmbeddingResult(result); await markLesson("embeddings-ppmi", true); }
    catch (e) { setError(e.message); }
  }
  async function runXorTraining() {
    try { setError(""); setXorResult(null); const result = await api("/api/deep-learning/xor", { method: "POST", body: JSON.stringify({ epochs: Number(xorEpochs), learning_rate: Number(xorLearningRate) }) }); setXorResult(result); await markLesson("deep-learning-xor", true); }
    catch (e) { setError(e.message); }
  }
  async function runMask() {
    try { setError(""); setMask(await api("/api/causal-mask", { method: "POST", body: JSON.stringify({ sequence_length: Number(maskLength) }) })); }
    catch (e) { setError(e.message); }
  }
  async function runPositions() {
    try {
      setError("");
      setPositionResult(null);
      const result = await api("/api/positional-encoding", {
        method: "POST",
        body: JSON.stringify({
          sequence_length: Number(positionLength),
          dimension: Number(positionDimension)
        })
      });
      setPositionResult(result);
    } catch (e) { setError(e.message); }
  }
  async function submitAuth(e) {
    e.preventDefault();
    if (authBusy) return;
    setAuthBusy(true); setError("");
    try {
      const endpoint = authMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const data = await api(endpoint, { method: "POST", body: JSON.stringify({ username: authUsername.trim(), password: authPassword }) });
      sessionStorage.setItem("studio_token", data.access_token);
      setAccount(data.user); setAuthPassword("");
      setProgress(await api("/api/progress"));
    } catch (err) { setError(err.message); }
    finally { setAuthBusy(false); }
  }
  async function signOut() {
    sessionStorage.removeItem("studio_token"); setAccount(null);
    try { setProgress(await api("/api/progress")); } catch {}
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
        <nav>{nav.map(([name, Icon]) => <button key={name} className={page === name ? "nav-link active" : "nav-link"} onClick={() => navigate(name)}><Icon size={16}/><span>{name}</span>{[].includes(name) && <i className="soon-dot"/>}</button>)}</nav>
        <div className="side-bottom"><span className={health === "Online" ? "status-dot" : "status-dot off"}/><span>Backend {health}</span><p>Learn it. Calculate it. Understand it.</p></div>
      </aside>
      <main className="main-area">
        <header className="topbar"><div><span>AI STUDIO</span><b>/</b>{page}</div><div className="top-meta"><span className="connection"><i className={health === "Online" ? "status-dot" : "status-dot off"}/>{health}</span><button className="account-trigger" onClick={() => navigate("Account")}>{account ? account.username : "Sign in"}</button></div></header>
        <div className="page-content">
          {error && <div className="error-banner" role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}

          {page === "AI Foundations" && <FoundationsCourse completedIds={completedIds} markLesson={markLesson}/>}
          {page === "Python Lab" && <PythonLab completedIds={completedIds} markLesson={markLesson}/>}
          {page === "Artificial Intelligence" && <AIConceptsCourse completedIds={completedIds} markLesson={markLesson}/>}
          {page === "Deep Learning" && <DeepLearningLab epochs={xorEpochs} setEpochs={setXorEpochs} learningRate={xorLearningRate} setLearningRate={setXorLearningRate} result={xorResult} run={runXorTraining} markLesson={markLesson}/>}
          {page === "AI Agents Lab" && <AgentLab task={agentTask} setTask={setAgentTask} tool={agentTool} setTool={setAgentTool} expression={agentExpression} setExpression={setAgentExpression} text={agentText} setText={setAgentText} documents={agentDocuments} setDocuments={setAgentDocuments} query={agentQuery} setQuery={setAgentQuery} result={agentResult} run={runAgent}/>}
          {page === "RAG Lab" && <RAGLab documents={ragDocuments} setDocuments={setRagDocuments} query={ragQuery} setQuery={setRagQuery} chunkSize={ragChunkSize} setChunkSize={setRagChunkSize} topK={ragTopK} setTopK={setRagTopK} result={ragResult} run={runRag} semanticResult={semanticRagResult} runSemantic={runSemanticRag}/>}
          {page === "Diffusion Lab" && <DiffusionLab markLesson={markLesson}/>}
          {page === "GAN Lab" && <GANLab markLesson={markLesson}/>}
          {page === "Generative AI" && <GenerativeAILab corpus={generationCorpus} setCorpus={setGenerationCorpus} prompt={generationPrompt} setPrompt={setGenerationPrompt} maxTokens={generationTokens} setMaxTokens={setGenerationTokens} temperature={generationTemperature} setTemperature={setGenerationTemperature} topK={generationTopK} setTopK={setGenerationTopK} topP={generationTopP} setTopP={setGenerationTopP} result={generationResult} run={runGeneration} tinySteps={tinyGptSteps} setTinySteps={setTinyGptSteps} tinyResult={tinyGptResult} runTinyGPT={runTinyGPT}/>}
          {page === "Embeddings Lab" && <EmbeddingsLab corpus={embeddingText} setCorpus={setEmbeddingText} windowSize={embeddingWindow} setWindowSize={setEmbeddingWindow} dimension={embeddingDimension} setDimension={setEmbeddingDimension} focusWord={embeddingFocus} setFocusWord={setEmbeddingFocus} result={embeddingResult} run={runEmbeddings}/>}
          {page === "Home" && <Home progressPercent={progressPercent} geminiReady={geminiReady} navigate={navigate} completed={completedIds.size}/>}
          {page === "Account" && <section className="account-page"><PageHeading eyebrow="YOUR LEARNING PROFILE" title="Account" desc="Sign in to keep lesson progress separate from guest sessions, or create a new account."/><div className="panel account-panel">{account ? <><span className="pill">SIGNED IN</span><h2>{account.username}</h2><p>Your completed lessons are saved to this account on this backend database.</p><button className="primary-button" onClick={signOut}>Sign out</button></> : <><div className="auth-tabs"><button className={authMode === "login" ? "active" : ""} onClick={() => setAuthMode("login")}>Sign in</button><button className={authMode === "register" ? "active" : ""} onClick={() => setAuthMode("register")}>Create account</button></div><form className="auth-form" onSubmit={submitAuth}><label>Username<input value={authUsername} onChange={e => setAuthUsername(e.target.value)} minLength={3} maxLength={30} pattern="[A-Za-z0-9_.-]+" required autoComplete="username" placeholder="your_username"/></label><label>Password<input type="password" value={authPassword} onChange={e => setAuthPassword(e.target.value)} minLength={authMode === "register" ? 10 : 1} maxLength={128} required autoComplete={authMode === "register" ? "new-password" : "current-password"} placeholder={authMode === "register" ? "At least 10 characters" : "Your password"}/></label><button className="primary-button" type="submit" disabled={authBusy}>{authBusy ? "Please wait…" : authMode === "register" ? "Create account" : "Sign in"}</button></form><p className="disclaimer">Passwords are stored as salted PBKDF2 hashes. Sessions last seven days. Use a unique password.</p></>}</div></section>}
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

          {page === "Mathematics Lab" && <section><PageHeading eyebrow="MATH FOUNDATIONS · LINEAR ALGEBRA · CALCULUS" title="Mathematics Lab" desc="Learn the mathematical building blocks behind machine learning, then verify them with live NumPy calculations."/><MathFoundations/><div className="panel lab-panel"><label>Operation<select value={mathOperation} onChange={e=>{setMathOperation(e.target.value);setMathResult(null);}}><option value="softmax">Softmax</option><option value="dot">Dot product</option><option value="cosine">Cosine similarity</option><option value="transpose">Matrix transpose</option><option value="matmul">Matrix multiplication</option></select></label><label>Input values (JSON array)<textarea rows={3} value={mathValues} onChange={e=>setMathValues(e.target.value)}/></label>{["dot","cosine","matmul"].includes(mathOperation)&&<label>Second vector / matrix (JSON array)<textarea rows={3} value={mathSecond} onChange={e=>setMathSecond(e.target.value)}/></label>}<button className="primary" onClick={runMath}>Calculate <Calculator size={15}/></button>{mathResult&&<div className="result-card"><span className="eyebrow">CALCULATION RESULT</span><h3>{mathResult.formula}</h3><p>Input shape: {JSON.stringify(mathResult.input_shape)}</p><pre>{JSON.stringify(mathResult.result,null,2)}</pre><p className="muted">The result was computed by the backend, not loaded from a fixed example.</p></div>}</div></section>}

          {page === "Tokenizer Lab" && <section><PageHeading eyebrow="TEXT TO TOKEN IDS" title="Tokenizer Lab" desc="Compare regex tokenization with a corpus-trained byte-level BPE merge algorithm."/><div className="panel lab-panel"><label>Input text<textarea value={text} onChange={e=>setText(e.target.value)} rows={3}/></label><div className="actions"><button className="primary" onClick={runTokenizer}>Run regex tokenizer <Play size={14}/></button><button className="secondary" onClick={()=>{setText("Transformers learn relationships between tokens.");setTokens(null);setBpeResult(null);}}>Reset <RotateCcw size={14}/></button></div>{tokens&&<TokenOutput data={tokens}/>}<p className="disclaimer">Regex baseline: readable word and punctuation splits. It is not a pretrained GPT tokenizer.</p></div><div className="panel lab-panel bpe-panel"><div className="panel-heading"><div><span className="eyebrow">BYTE PAIR ENCODING · TRAIN FROM INPUT</span><h2>Byte-level BPE Trainer</h2></div><span className="pill">REAL MERGE ALGORITHM</span></div><p className="muted">Starts from 256 UTF-8 byte tokens, repeatedly merges the most frequent adjacent pair, then encodes your text with the learned vocabulary.</p><label>Target vocabulary size · 257–512<input type="number" min="257" max="512" value={bpeVocabSize} onChange={e=>setBpeVocabSize(Math.max(257,Math.min(512,Number(e.target.value)||257)))}/></label><button className="primary" onClick={runBpe}>Train BPE and tokenize <Sparkles size={14}/></button>{bpeResult&&<BPEResult data={bpeResult}/>}<p className="disclaimer">This is trained only on the current text. It is not GPT-2/tiktoken's pretrained vocabulary or token IDs.</p></div></section>}

          {page === "Attention Visualizer" && <section>
            <PageHeading eyebrow="Q K V → SCORES → SOFTMAX → OUTPUT" title="Self-Attention Visualizer" desc="Inspect how one token queries every allowed token, turns scores into probabilities, and combines value vectors."/>
            <div className="panel lab-panel">
              <label>Input text<textarea value={text} onChange={e=>setText(e.target.value)} rows={2}/></label>
              <label className="check-label"><input type="checkbox" checked={causal} onChange={e=>{setCausal(e.target.checked);setAttention(null);}}/> Apply causal mask (block future tokens)</label>
              <button className="primary" onClick={runAttention}>Calculate attention <Activity size={15}/></button>
              {attention&&<>
                <p className="disclaimer">{attention.explanation}</p>
                <div className="attention-inspector">
                  <div className="attention-inspector-heading"><div><span className="eyebrow">STEP 1 · CHOOSE A QUERY TOKEN</span><h3>Which token is paying attention?</h3></div><span className="pill">{attention.tokens.length} tokens</span></div>
                  <div className="attention-token-picker">{attention.tokens.map((token,i)=><button type="button" key={i} className={selectedQuery===i?"attention-token active":"attention-token"} onClick={()=>setSelectedQuery(i)}><small>POSITION {i}</small><b>{token}</b></button>)}</div>
                  <div className="attention-focus-grid">
                    <div className="attention-focus-card"><span className="eyebrow">QUERY (Q)</span><h3>{attention.tokens[selectedQuery]}</h3><p>The selected token asks what information it needs.</p></div>
                    <div className="attention-focus-card"><span className="eyebrow">KEYS (K)</span><h3>{attention.tokens.length} candidates</h3><p>Every key is compared with the selected query using a dot product.</p></div>
                    <div className="attention-focus-card"><span className="eyebrow">VALUES (V)</span><h3>Information vectors</h3><p>The final weights determine how much of each value is combined.</p></div>
                  </div>
                  <div className="attention-inspector-heading"><div><span className="eyebrow">STEP 2 · ATTENTION DISTRIBUTION</span><h3>Where does “{attention.tokens[selectedQuery]}” look?</h3></div></div>
                  <div className="attention-weight-list">{attention.tokens.map((token,i)=>{const weight=attention.attention_matrix[selectedQuery][i];const blocked=attention.causal&&i>selectedQuery;return <div className={blocked?"attention-weight-row blocked":"attention-weight-row"} key={i}><span className="attention-weight-token">{token}</span><div className="attention-weight-track"><i style={{width:(weight*100)+"%"}}/></div><b>{blocked?"Blocked":(weight*100).toFixed(1)+"%"}</b></div>})}</div>
                  <p className="muted">Each row of the attention matrix sums to 1.0. With causal masking enabled, future positions receive zero probability.</p>
                </div>
                <Matrix title="Full attention weight matrix" tokens={attention.tokens} values={attention.attention_matrix}/>
                <Matrix title="Scaled attention score matrix" tokens={attention.tokens} values={attention.scores}/>
                <div className="attention-matrices"><Matrix title="Query vectors (Q)" tokens={Array.from({length:attention.queries[0].length},(_,i)=>"d"+i)} rowLabels={attention.tokens} values={attention.queries}/><Matrix title="Key vectors (K)" tokens={Array.from({length:attention.keys[0].length},(_,i)=>"d"+i)} rowLabels={attention.tokens} values={attention.keys}/><Matrix title="Value vectors (V)" tokens={Array.from({length:attention.values[0].length},(_,i)=>"d"+i)} rowLabels={attention.tokens} values={attention.values}/></div>
                <div className="result-card"><span className="eyebrow">STEP 3 · CONTEXTUAL OUTPUT</span><h3>Output vector for “{attention.tokens[selectedQuery]}”</h3><p className="muted">This vector is the weighted sum of all permitted value vectors for the selected query.</p><div className="attention-output-vector">{attention.output[selectedQuery].map((v,i)=><div key={i}><small>d{i}</small><b>{Number(v).toFixed(3)}</b></div>)}</div></div>
              </>}
            </div>
          </section>}

          {page === "Causal Mask Lab" && <section><PageHeading eyebrow="AUTOREGRESSIVE ATTENTION" title="Causal Mask Lab" desc="Generate a lower-triangular mask and inspect which token positions can see each other."/><div className="panel lab-panel"><label>Sequence length <input type="number" min="1" max="64" value={maskLength} onChange={e=>{setMaskLength(e.target.value);setMask(null);}}/></label><button className="primary" onClick={runMask}>Generate causal mask <Grid3X3 size={15}/></button>{mask&&<><div className="matrix-section"><h3>Visibility matrix</h3><p className="muted">1 = visible · 0 = blocked future position</p><div className="heatmap-grid" style={{gridTemplateColumns:"repeat("+mask.sequence_length+", minmax(34px,1fr))"}}>{mask.mask.flatMap((row,i)=>row.map((v,j)=><div key={i+"-"+j} className={v?"heat-cell visible":"heat-cell blocked"} title={"Query "+(i+1)+", key "+(j+1)}>{v}</div>))}</div><div className="heat-legend"><span><i className="legend-visible"/> Visible</span><span><i className="legend-blocked"/> Future token blocked</span></div></div><p className="disclaimer">At position i, causal attention permits keys at positions 0 through i. This prevents the decoder from using future tokens during next-token prediction.</p></>}</div></section>}

          {page === "Positional Encoding Lab" && <section><PageHeading eyebrow="SINUSOIDAL POSITION SIGNALS" title="Positional Encoding Lab" desc="Calculate the original Transformer sinusoidal positional encoding and compare values across positions and dimensions."/><div className="panel lab-panel"><div className="field-grid"><label>Sequence length <input type="number" min="1" max="64" value={positionLength} onChange={e=>{setPositionLength(e.target.value);setPositionResult(null);}}/></label><label>Embedding dimension <input type="number" min="2" max="128" step="2" value={positionDimension} onChange={e=>{setPositionDimension(e.target.value);setPositionResult(null);}}/></label></div><button className="primary" onClick={runPositions}>Calculate positional encoding <Waves size={15}/></button>{positionResult&&<><div className="matrix-section"><h3>Position × dimension values</h3><div className="table-scroll"><table><thead><tr><th>Position</th>{Array.from({length:positionResult.dimension},(_,i)=><th key={i}>d{i}</th>)}</tr></thead><tbody>{positionResult.encoding.map((row,i)=><tr key={i}><th>{i}</th>{row.map((v,j)=><td key={j} style={{background:"rgba(124,92,230,"+(0.08+Math.abs(v)*0.35)+")"}}>{Number(v).toFixed(3)}</td>)}</tr>)}</tbody></table></div></div><p className="disclaimer">{positionResult.note} Even dimensions use sine; odd dimensions use cosine. These values encode position, not semantic meaning.</p></>}</div></section>}

          {page === "Machine Learning" && <MachineLearningLab regressionX={regressionX} setRegressionX={setRegressionX} regressionY={regressionY} setRegressionY={setRegressionY} regressionResult={regressionResult} runRegression={runRegression} clusterPoints={clusterPoints} setClusterPoints={setClusterPoints} clusterK={clusterK} setClusterK={setClusterK} clusterIterations={clusterIterations} setClusterIterations={setClusterIterations} clusterResult={clusterResult} runKMeans={runKMeans} classificationFeatures={classificationFeatures} setClassificationFeatures={setClassificationFeatures} classificationLabels={classificationLabels} setClassificationLabels={setClassificationLabels} classificationEpochs={classificationEpochs} setClassificationEpochs={setClassificationEpochs} classificationResult={classificationResult} runClassification={runClassification}/> } 
          {page === "GPT Architecture" && <section><PageHeading eyebrow="COMPARE THE THREE MAIN FAMILIES" title="GPT & Transformer Architectures" desc="Understand how information flows through encoder-only, decoder-only and encoder-decoder models."/><div className="architecture-grid"><Architecture title="BERT" kind="Encoder-only" desc="Uses bidirectional self-attention to build contextual representations. Commonly used for language understanding tasks." flow="Input → Embeddings → Bidirectional Encoder → Contextual representations"/><Architecture title="GPT" kind="Decoder-only" desc="Uses causal self-attention. It predicts the next token autoregressively and is widely used for text generation." flow="Input → Embeddings → Masked Decoder Blocks → Vocabulary logits → Next token"/><Architecture title="Original Transformer / T5" kind="Encoder-decoder" desc="The encoder processes source information. The decoder uses causal self-attention and cross-attention to generate an output sequence." flow="Source → Encoder → Encoder states → Decoder + Cross-attention → Output"/></div></section>}
          {page === "Architecture Visualizer" && <ArchitectureExplorer/>}

          {page === "AI Tutor" && <section><PageHeading eyebrow="GEMINI-POWERED PROFESSOR" title="AI Learning Tutor" desc="Ask your actual question. The tutor uses the configured Gemini backend and recent conversation context."/><div className="panel tutor-panel"><div className="tutor-status"><span className={geminiReady?"pill success":"pill"}>{geminiReady?"API KEY CONFIGURED":"API KEY REQUIRED"}</span><span className="muted">{model}</span></div><label>Learning level<select value={level} onChange={e=>setLevel(e.target.value)}><option value="beginner">Beginner</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></select></label><div className="chat-history">{messages.length===0&&<div className="empty-state"><Sparkles size={25}/><h3>What would you like to understand?</h3><p>For example: Explain Query, Key and Value using a simple sentence.</p></div>}{messages.map((m,i)=><div className={"chat-bubble "+m.role} key={i}><b>{m.role==="user"?"YOU":"AI TUTOR"}</b><p>{m.content}</p></div>)}{busy&&<div className="chat-bubble assistant"><b>AI TUTOR</b><p>Thinking…</p></div>}</div><form className="chat-input" onSubmit={sendMessage}><input value={message} onChange={e=>setMessage(e.target.value)} placeholder="Ask your AI/ML question…" disabled={busy}/><button className="primary" disabled={busy||!message.trim()}><Send size={16}/></button></form><p className="disclaimer">Your Gemini API key remains on the backend. API access and quotas depend on Google's current account terms.</p></div></section>}

          {page === "Quizzes and Assessments" && <section><PageHeading eyebrow="CHECK YOUR UNDERSTANDING" title="Quizzes & Assessments" desc="Test your understanding across AI, machine learning, deep learning, Transformers, embeddings, generation, RAG and agents."/><div className="panel quiz-panel">{quiz.map((q,i)=><div className="question" key={q.id}><b>{i+1}. {q.question}</b>{q.options.map((o,j)=><label className="option" key={j}><input type="radio" name={q.id} checked={Number(answers[q.id])===j} onChange={()=>{setAnswers(a=>({...a,[q.id]:j}));setQuizResult(null);}}/>{o}</label>)}{quizResult&&<p className={Number(answers[q.id])===q.answer?"correct":"incorrect"}>{Number(answers[q.id])===q.answer?"Correct. ":"Not quite. "} {q.explanation}</p>}</div>)}<div className="actions"><button className="primary" onClick={submitQuiz}>Submit answers</button><button className="secondary" onClick={()=>{setAnswers({});setQuizResult(null);}}>Retry</button></div>{quizResult&&<h3 className="score">Your score: {quizResult.score} / {quizResult.total}</h3>}</div></section>}

          {page === "Learning Progress" && <section><PageHeading eyebrow="SAVED IN THIS PROJECT" title="Learning Progress" desc="Completion is saved in the backend SQLite database on the machine running the API."/><div className="panel progress-panel"><div className="progress-top"><strong>{progressPercent}%</strong><span>{lessons.filter(x=>completedIds.has(x[0])).length} of {lessons.length} tracked lessons completed</span></div><div className="progress-track"><i style={{width:progressPercent+"%"}}/></div>{lessons.map(([id,title,area])=><label className="progress-row" key={id}><span><b>{title}</b><small>{area}</small></span><input type="checkbox" checked={completedIds.has(id)} onChange={e=>markLesson(id,e.target.checked)}/></label>)}</div></section>}

          {page === "Settings" && <section><PageHeading eyebrow="APPLICATION STATUS" title="Settings" desc="Check backend connectivity and configure the tutor securely."/><div className="panel settings-panel"><div className="setting-row"><span>Backend status</span><b>{health}</b></div><div className="setting-row"><span>Gemini API</span><b>{geminiReady?"Configured":"Not configured"}</b></div><div className="setting-row"><span>Configured model</span><b>{model||"Unavailable"}</b></div><div className="setting-row"><span>Progress storage</span><b>SQLite on backend</b></div><p className="disclaimer"><LockKeyhole size={14}/> Add GEMINI_API_KEY only to the private backend .env file. Never place it in frontend source code or commit it to GitHub.</p></div></section>}

          <footer>TRANSFORMER GPT AI STUDIO <span>Educational calculations • Not a pretrained GPT model</span></footer>
        </div>
      </main>
    </div>
  );
}


const architectureLessons = {
  "Encoder-only": {
    title:"BERT-style encoder", purpose:"Build contextual representations using both left and right context.",
    input:"Input tokens", layers:[
      ["Token + position embeddings","Convert token IDs into vectors and add position information.","Each input position receives a token vector combined with its position signal."],
      ["Multi-head self-attention","Let each token gather information from every input position.","Attention is bidirectional: a token can use words before and after it."],
      ["Add & layer normalization","Add the residual connection and normalize activations.","Residual paths help information and gradients move through deep networks."],
      ["Feed-forward network","Apply a position-wise nonlinear transformation.","The same feed-forward network is applied independently at every sequence position."],
      ["Repeat encoder blocks","Stack multiple attention and feed-forward blocks.","Each block refines the contextual representation."],
      ["Contextual output vectors","Return a vector for each input token.","These vectors can support classification, tagging and retrieval tasks."]
    ], output:"Contextual token representations"
  },
  "Decoder-only": {
    title:"GPT-style decoder", purpose:"Predict the next token from the tokens that came before it.",
    input:"Prompt / previous tokens", layers:[
      ["Token + position embeddings","Map token IDs to vectors and encode their order.","The model starts with one representation per token position."],
      ["Masked multi-head self-attention","Mix information only from the current and earlier positions.","A causal mask blocks future positions so training matches left-to-right generation."],
      ["Add & layer normalization","Preserve a residual path and stabilize each block.","The residual connection adds the sublayer input back to its output."],
      ["Feed-forward network","Transform each position's features with a nonlinear network.","This expands and projects features independently at each token position."],
      ["Repeat decoder blocks","Apply many masked-attention and feed-forward layers.","Modern GPT-style models stack decoder blocks to build richer context."],
      ["Final normalization + linear head","Convert the final hidden state into vocabulary scores.","The final position provides logits for the next-token prediction."],
      ["Softmax + decoding","Turn logits into probabilities and select a token.","Greedy decoding or sampling chooses a token, which is appended to the context."]
    ], output:"Next-token probabilities → selected token"
  },
  "Encoder-decoder": {
    title:"Original Transformer / T5-style", purpose:"Transform an input sequence into a related output sequence.",
    input:"Source sequence", layers:[
      ["Source embeddings + positions","Represent the source tokens and their order.","The encoder receives the complete source sequence."],
      ["Encoder self-attention","Let source tokens exchange information bidirectionally.","Every source token can attend to all source positions."],
      ["Encoder feed-forward blocks","Refine each source position's representation.","The final encoder states summarize source context."],
      ["Target embeddings + causal mask","Represent generated target tokens without exposing future outputs.","The decoder sees only earlier target positions during generation."],
      ["Decoder masked self-attention","Build context from the target prefix.","Causal masking preserves autoregressive output generation."],
      ["Cross-attention","Let target positions attend to encoder output states.","Decoder queries use encoder keys and values to retrieve source information."],
      ["Decoder feed-forward + output head","Refine target states and produce vocabulary logits.","The model predicts the next target token and repeats until completion."]
    ], output:"Generated target sequence"
  }
};
function ArchitectureExplorer(){
  const [family,setFamily]=useState("Decoder-only");
  const [selected,setSelected]=useState(0);
  const model=architectureLessons[family];
  const current=model.layers[selected];
  return <section className="architecture-explorer">
    <PageHeading eyebrow="INTERACTIVE MODEL ANATOMY" title="Architecture Visualizer" desc="Choose a Transformer family, select any layer, and inspect what information enters, what happens inside, and what comes out."/>
    <div className="architecture-switcher">{Object.keys(architectureLessons).map(name=><button key={name} className={family===name?"architecture-choice active":"architecture-choice"} onClick={()=>{setFamily(name);setSelected(0);}}>{name}</button>)}</div>
    <div className="architecture-intro"><div><span className="eyebrow">MODEL FAMILY</span><h2>{model.title}</h2><p>{model.purpose}</p></div><span className="pill">{model.layers.length} main stages</span></div>
    <div className="architecture-flow-layout">
      <div className="architecture-flow">
        <div className="architecture-endpoint"><small>INPUT</small><b>{model.input}</b></div>
        {model.layers.map((layer,i)=><div className="architecture-flow-step" key={layer[0]}><div className="architecture-arrow">↓</div><button className={selected===i?"architecture-node selected":"architecture-node"} onClick={()=>setSelected(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{layer[0]}</b><small>{selected===i?"SELECTED · INSPECT DETAILS":"SELECT TO INSPECT"}</small></button></div>)}
        <div className="architecture-arrow">↓</div><div className="architecture-endpoint output"><small>OUTPUT</small><b>{model.output}</b></div>
      </div>
      <aside className="architecture-detail panel"><span className="eyebrow">LAYER {selected+1} / {model.layers.length}</span><h2>{current[0]}</h2><p>{current[1]}</p><div className="architecture-detail-note"><b>What happens here?</b><p>{current[2]}</p></div><div className="architecture-detail-controls"><button className="secondary" disabled={selected===0} onClick={()=>setSelected(s=>s-1)}>Previous</button><button className="primary" disabled={selected===model.layers.length-1} onClick={()=>setSelected(s=>s+1)}>Next layer <ChevronRight size={14}/></button></div><p className="disclaimer">Conceptual architecture diagram. It explains the data flow; it does not run pretrained BERT, GPT or T5 weights.</p></aside>
    </div>
  </section>;
}

const foundationLessons = [
  {id:"ai-foundations",title:"What is Artificial Intelligence?",goal:"Understand AI as the broad field of building systems that perform tasks associated with intelligent behaviour.",body:"Artificial Intelligence (AI) is the field of creating computer systems that perform tasks such as perception, language understanding, planning and decision support. AI is not one single algorithm: it includes rule-based systems, search, machine learning and many other approaches.",example:"A rule-based spam filter can be AI without learning from data. A voice assistant combines speech recognition, language processing and decision systems.",takeaway:"AI is the broad umbrella. Not every AI system learns from examples."},
  {id:"ai-vs-ml",title:"AI, Machine Learning and Deep Learning",goal:"See how ML and DL fit inside the wider AI field.",body:"Machine Learning (ML) is a subset of AI in which a system learns patterns from data instead of relying only on hand-written rules. Deep Learning (DL) is a subset of ML that uses neural networks with many layers to learn representations.",example:"AI → Machine Learning → Deep Learning. A decision tree is ML but not deep learning. A multi-layer neural network is deep learning.",takeaway:"Every deep-learning system is machine learning, and ML is part of AI; the reverse is not always true."},
  {id:"ml-types",title:"Supervised, unsupervised and reinforcement learning",goal:"Distinguish the three common learning setups.",body:"Supervised learning uses labelled examples (inputs paired with target answers). Unsupervised learning finds structure in data without target labels. Reinforcement learning trains an agent to choose actions using rewards and penalties from an environment.",example:"Supervised: predict house prices from past sales. Unsupervised: group customers by purchasing patterns. Reinforcement: learn a game strategy from reward signals.",takeaway:"The key difference is the feedback available during learning: labels, structure discovery, or reward."},
  {id:"ml-workflow",title:"The machine learning workflow",goal:"Learn the practical sequence used to build a reliable model.",body:"A typical workflow defines the problem, collects and inspects data, cleans it, creates features, splits data into training/validation/test sets, fits a baseline model, evaluates it, improves it and monitors it after deployment.",example:"For house-price prediction, keep a test set unseen during model selection. Fit preprocessing only on training data to avoid data leakage.",takeaway:"Good data splitting and leakage prevention matter as much as choosing an algorithm."},
  {id:"evaluation",title:"Model evaluation and generalization",goal:"Understand how to tell whether a model works beyond its training examples.",body:"A model generalizes when it performs well on new, unseen data. Overfitting means it memorizes training details and performs poorly on new examples. Underfitting means it is too simple to capture useful patterns. Metrics must match the task.",example:"Regression commonly uses MAE, MSE or RMSE. Classification may use precision, recall, F1 and a confusion matrix. Accuracy alone can mislead on imbalanced data.",takeaway:"Evaluate on held-out data and choose metrics that reflect the real cost of mistakes."},
  {id:"responsible-ai",title:"Responsible and trustworthy AI",goal:"Recognize practical risks that must be managed when building AI systems.",body:"AI systems can reproduce bias in data, expose private information, make unreliable predictions or be misused. Responsible development includes data minimization, consent, security, explainability where appropriate, human oversight, robustness testing and monitoring.",example:"A hiring model trained on historically biased decisions may repeat those patterns. Audit outcomes across relevant groups and keep meaningful human review.",takeaway:"A technically accurate model is not automatically fair, safe or appropriate to deploy."}
];

const aiConceptLessons = [
  {id:"ai-search",title:"Search and state spaces",goal:"Understand how an AI system explores possible states to reach a goal.",body:"A search problem defines an initial state, possible actions, a transition model and a goal test. Breadth-first search explores by depth, depth-first search explores a branch deeply, and A* uses path cost plus a heuristic estimate.",example:"A route planner can represent locations as states and roads as actions. A* prioritizes paths using the distance already travelled plus an estimate of remaining distance.",takeaway:"Search is systematic exploration; the representation and heuristic strongly affect efficiency."},
  {id:"ai-knowledge",title:"Knowledge representation",goal:"Learn how facts and relationships can be represented for reasoning.",body:"AI systems may represent knowledge with logical statements, rules, graphs, ontologies or structured records. A representation should make important entities and relationships explicit and support the inferences required by the task.",example:"A knowledge graph can represent (Paris, capital_of, France). A rule might state: if a person is a parent of someone, then they are a relative of that person.",takeaway:"Knowledge representation determines what a system can express and infer."},
  {id:"ai-reasoning",title:"Logic and reasoning",goal:"Distinguish rule-based inference from uncertain reasoning.",body:"Deductive reasoning derives conclusions that follow from premises and rules. Probabilistic reasoning represents uncertainty, for example with conditional probabilities. Real AI systems may combine rules, learned patterns and confidence estimates.",example:"If all mammals are animals and whales are mammals, deductive reasoning concludes whales are animals. A medical classifier instead estimates probabilities from evidence.",takeaway:"A plausible prediction is not the same as a logically guaranteed conclusion."},
  {id:"ai-planning",title:"Planning and decision making",goal:"Understand how an AI system chooses actions to achieve goals.",body:"Planning defines states, actions, preconditions and effects. A planner searches for an action sequence that reaches a goal while respecting constraints. Decision-making may also account for costs, rewards and uncertainty.",example:"A warehouse robot plans a route while avoiding blocked aisles and minimizing travel distance. If an aisle becomes blocked, it updates the plan.",takeaway:"Planning connects goals to sequences of actions and must adapt when the world changes."},
  {id:"ai-perception",title:"Perception and natural language",goal:"See how AI systems convert raw signals into useful representations.",body:"Perception includes extracting information from images, audio and sensor data. Natural Language Processing handles text and speech tasks such as tokenization, classification, translation and question answering.",example:"A speech system converts audio into text, then a language component interprets the request. A vision system may detect objects and their locations in an image.",takeaway:"Perception turns raw inputs into structured signals that downstream reasoning can use."},
  {id:"ai-limits",title:"AI evaluation and limitations",goal:"Understand why AI outputs require evaluation and human oversight.",body:"AI systems can fail when inputs differ from training data, when objectives are poorly specified or when evidence is incomplete. Evaluate task performance, robustness, fairness, privacy and safety in the context where the system will be used.",example:"A navigation system trained on ordinary roads may struggle with unusual closures. Monitoring and safe fallback behaviour are important after deployment.",takeaway:"AI is a tool with measurable strengths and limitations, not a guarantee of correctness."}
];

function AIConceptsCourse({completedIds,markLesson}) {
  const [selected,setSelected]=useState(0);
  const lesson=aiConceptLessons[selected];
  const done=completedIds.has(lesson.id);
  return <section><PageHeading eyebrow="CORE AI CONCEPTS · 6 LESSONS" title="Artificial Intelligence" desc="Explore the foundations behind search, knowledge, reasoning, planning, perception and responsible AI systems."/><div className="foundations-layout"><nav className="foundations-lessons" aria-label="AI concept lessons">{aiConceptLessons.map((item,i)=><button key={item.id} className={selected===i?"foundation-lesson active":"foundation-lesson"} onClick={()=>setSelected(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{item.title}</b>{completedIds.has(item.id)&&<CheckCircle2 size={15}/>}</button>)}</nav><article className="panel foundation-content"><span className="eyebrow">LESSON {selected+1} OF {aiConceptLessons.length}</span><h2>{lesson.title}</h2><p className="foundation-goal">{lesson.goal}</p><div className="foundation-section"><h3>Explanation</h3><p>{lesson.body}</p></div><div className="foundation-example"><b>Example</b><p>{lesson.example}</p></div><div className="foundation-takeaway"><b>Remember</b><p>{lesson.takeaway}</p></div><div className="stage-controls"><button className="secondary" disabled={selected===0} onClick={()=>setSelected(v=>v-1)}>Previous lesson</button><button className={done?"secondary":"primary"} onClick={()=>markLesson(lesson.id,!done)}>{done?"Mark incomplete":"Mark lesson complete"}</button><button className="primary" disabled={selected===aiConceptLessons.length-1} onClick={()=>setSelected(v=>v+1)}>Next lesson <ChevronRight size={14}/></button></div></article></div></section>;
}


const mathFoundationLessons = [
  {title:"Scalars, vectors and tensors",goal:"Recognize the data structures used to represent numerical information.",formula:"Scalar: 3   ·   Vector: [2, 4, 6]   ·   Matrix: [[1, 2], [3, 4]]",body:"A scalar is one number. A vector is an ordered list of numbers. A matrix is a rectangular grid of numbers. A tensor is a general multi-dimensional array. In ML, one example may be a vector, a batch may be a matrix, and a batch of images may be a higher-dimensional tensor.",example:"A grayscale image of height 28 and width 28 can be represented as a 28 × 28 matrix; a batch of 32 images has shape 32 × 28 × 28.",takeaway:"Always inspect array shapes. Shape mismatches are a common source of ML bugs."},
  {title:"Matrix operations",goal:"Understand how matrices transform batches of features.",formula:"A ∈ ℝᵐˣⁿ,  B ∈ ℝⁿˣᵖ  ⇒  AB ∈ ℝᵐˣᵖ",body:"Matrix multiplication combines rows of the first matrix with columns of the second. The inner dimensions must match. Neural-network dense layers use matrix multiplication to transform input features into activations.",example:"If a batch has 8 examples and each has 3 features, X has shape (8, 3). A layer with 5 neurons uses a weight matrix of shape (3, 5), producing (8, 5).",takeaway:"The output shape keeps the outer dimensions: (m, n) × (n, p) gives (m, p)."},
  {title:"Dot product and cosine similarity",goal:"Measure alignment between two vectors.",formula:"a · b = Σ aᵢbᵢ     cos(θ) = (a · b) / (‖a‖‖b‖)",body:"The dot product multiplies corresponding components and sums them. Cosine similarity divides the dot product by both vector magnitudes, measuring direction similarity independently of scale (for non-zero vectors).",example:"Embedding retrieval often ranks document vectors by cosine similarity. A value closer to 1 means the vectors point in similar directions.",takeaway:"Cosine similarity is useful for semantic retrieval, but vector quality and normalization still matter."},
  {title:"Probability and softmax",goal:"Convert arbitrary scores into a probability distribution.",formula:"softmax(zᵢ) = exp(zᵢ) / Σⱼ exp(zⱼ)",body:"Softmax exponentiates each score and normalizes by the sum. Its outputs are non-negative and sum to one. It is commonly used to turn classification logits into class probabilities.",example:"For logits [2, 1, 0], the largest logit receives the largest probability, but all classes retain a probability greater than zero.",takeaway:"Logits are raw scores; softmax probabilities are normalized model outputs."},
  {title:"Derivatives and gradients",goal:"Understand the direction and rate of change of a loss function.",formula:"∂L/∂w  =  gradient of loss L with respect to parameter w",body:"A derivative measures how a function changes as an input changes. For many parameters, partial derivatives form a gradient vector. Backpropagation applies the chain rule to efficiently calculate gradients through a neural network.",example:"If increasing a weight makes the loss larger, its positive gradient tells gradient descent to move that weight downward.",takeaway:"Gradients connect a model's prediction error to the parameters that can reduce it."},
  {title:"Gradient descent and learning rate",goal:"See how an optimizer updates model parameters.",formula:"wₜ₊₁ = wₜ − η · ∇L(wₜ)",body:"Gradient descent updates parameters in the opposite direction of the loss gradient. The learning rate η controls the step size. Too small can make learning slow; too large can overshoot or diverge.",example:"Training repeatedly performs forward prediction, loss calculation, backpropagation and parameter updates. Validation data helps detect overfitting.",takeaway:"Learning is an optimization process: use gradients to reduce a defined objective."}
];
function MathFoundations() {
  const [selected,setSelected]=useState(0);
  const lesson=mathFoundationLessons[selected];
  return <div className="math-foundations"><div className="foundations-layout"><nav className="foundations-lessons" aria-label="Mathematics topics">{mathFoundationLessons.map((item,i)=><button key={item.title} className={selected===i?"foundation-lesson active":"foundation-lesson"} onClick={()=>setSelected(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{item.title}</b></button>)}</nav><article className="panel foundation-content"><span className="eyebrow">MATHEMATICS TOPIC {selected+1} / {mathFoundationLessons.length}</span><h2>{lesson.title}</h2><p className="foundation-goal">{lesson.goal}</p><div className="math-formula">{lesson.formula}</div><div className="foundation-section"><h3>Explanation</h3><p>{lesson.body}</p></div><div className="foundation-example"><b>Example</b><p>{lesson.example}</p></div><div className="foundation-takeaway"><b>Remember</b><p>{lesson.takeaway}</p></div><div className="stage-controls"><button className="secondary" disabled={selected===0} onClick={()=>setSelected(v=>v-1)}>Previous topic</button><button className="primary" disabled={selected===mathFoundationLessons.length-1} onClick={()=>setSelected(v=>v+1)}>Next topic <ChevronRight size={14}/></button></div></article></div></div>;
}

function FoundationsCourse({completedIds,markLesson}) {
  const [selected,setSelected]=useState(0);
  const lesson=foundationLessons[selected];
  const done=completedIds.has(lesson.id);
  return <section className="foundations-course">
    <PageHeading eyebrow="BEGINNER-FRIENDLY COURSE · 6 LESSONS" title="AI Foundations" desc="Start with the big picture, learn the main machine-learning approaches, and understand how models are evaluated responsibly."/>
    <div className="foundations-layout"><nav className="foundations-lessons" aria-label="AI foundations lessons">{foundationLessons.map((item,i)=><button key={item.id} className={selected===i?"foundation-lesson active":"foundation-lesson"} onClick={()=>setSelected(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{item.title}</b>{completedIds.has(item.id)&&<CheckCircle2 size={15}/>}</button>)}</nav>
      <article className="panel foundation-content"><span className="eyebrow">LESSON {selected+1} OF {foundationLessons.length}</span><h2>{lesson.title}</h2><p className="foundation-goal">{lesson.goal}</p><div className="foundation-section"><h3>Explanation</h3><p>{lesson.body}</p></div><div className="foundation-example"><b>Example</b><p>{lesson.example}</p></div><div className="foundation-takeaway"><b>Remember</b><p>{lesson.takeaway}</p></div><div className="stage-controls"><button className="secondary" disabled={selected===0} onClick={()=>setSelected(i=>i-1)}>Previous lesson</button><button className={done?"secondary":"primary"} onClick={()=>markLesson(lesson.id,!done)}>{done?"Mark incomplete":"Mark lesson complete"}</button><button className="primary" disabled={selected===foundationLessons.length-1} onClick={()=>setSelected(i=>i+1)}>Next lesson <ChevronRight size={14}/></button></div><p className="disclaimer">Learning note: these lessons introduce core concepts. Later labs will provide hands-on experiments with real datasets and models.</p></article>
    </div>
  </section>;
}

const pythonLessons = [
  {title:"Variables and data types",goal:"Store values and inspect their types.",code:"name = \"Ada\"\nage = 36\nheight = 1.65\nis_student = False\n\nprint(name, type(name))\nprint(age, type(age))",output:"Ada <class 'str'>\n36 <class 'int'>",explanation:"Variables are names bound to objects. Common built-in types include str, int, float and bool."},
  {title:"Lists and loops",goal:"Work with ordered collections and repeat an operation.",code:"scores = [82, 91, 76, 88]\ntotal = 0\nfor score in scores:\n    total += score\n\nprint(total)\nprint(total / len(scores))",output:"337\n84.25",explanation:"A list stores an ordered sequence. A for loop visits each item, and len() returns the number of items."},
  {title:"Dictionaries",goal:"Store and retrieve values using keys.",code:"student = {\n    \"name\": \"Maya\",\n    \"score\": 92,\n}\n\nstudent[\"passed\"] = True\nprint(student[\"name\"])\nprint(student[\"passed\"])",output:"Maya\nTrue",explanation:"Dictionaries map unique keys to values. They are useful for structured records and fast key-based lookup."},
  {title:"Functions",goal:"Package reusable logic into a named block.",code:"def calculate_average(values):\n    if not values:\n        return 0\n    return sum(values) / len(values)\n\nprint(calculate_average([4, 6, 8]))",output:"6.0",explanation:"Functions accept parameters, execute a reusable body and can return a result. Empty-input handling avoids division by zero."},
  {title:"Conditions and boolean logic",goal:"Make a decision based on a condition.",code:"temperature = 31\nif temperature >= 35:\n    status = \"hot\"\nelif temperature >= 25:\n    status = \"warm\"\nelse:\n    status = \"cool\"\n\nprint(status)",output:"warm",explanation:"if, elif and else select a branch. Comparisons produce booleans, and and/or/not combine conditions."},
  {title:"Exceptions and safe input handling",goal:"Handle expected errors without crashing the whole program.",code:"raw_value = \"42\"\ntry:\n    number = int(raw_value)\n    print(number * 2)\nexcept ValueError:\n    print(\"Please enter a whole number\")",output:"84",explanation:"Exceptions represent runtime errors. A try/except block handles a specific failure such as invalid integer conversion."}
];

function PythonLab({completedIds,markLesson}) {
  const [selected,setSelected]=useState(0);
  const lesson=pythonLessons[selected];
  const done=completedIds.has("python-foundations");
  return <section><PageHeading eyebrow="PYTHON FUNDAMENTALS · CURATED EXAMPLES" title="Python Lab" desc="Learn core Python syntax through short examples with explanations and expected output. These examples are reviewed teaching snippets, not arbitrary code execution."/><div className="foundations-layout"><nav className="foundations-lessons" aria-label="Python lessons">{pythonLessons.map((item,i)=><button key={item.title} className={selected===i?"foundation-lesson active":"foundation-lesson"} onClick={()=>setSelected(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{item.title}</b></button>)}</nav><article className="panel foundation-content"><span className="eyebrow">PYTHON LESSON {selected+1} / {pythonLessons.length}</span><h2>{lesson.title}</h2><p className="foundation-goal">{lesson.goal}</p><div className="python-code-block"><b>Example code</b><pre>{lesson.code}</pre></div><div className="python-output-block"><b>Expected output</b><pre>{lesson.output}</pre></div><div className="foundation-takeaway"><b>Explanation</b><p>{lesson.explanation}</p></div><div className="stage-controls"><button className="secondary" disabled={selected===0} onClick={()=>setSelected(i=>i-1)}>Previous</button><button className={done?"secondary":"primary"} onClick={()=>markLesson("python-foundations",!done)}>{done?"Mark course incomplete":"Mark course complete"}</button><button className="primary" disabled={selected===pythonLessons.length-1} onClick={()=>setSelected(i=>i+1)}>Next example <ChevronRight size={14}/></button></div><p className="disclaimer">For safety, this version shows trusted examples and their outputs. It does not execute arbitrary code submitted in the browser.</p></article></div></section>;
}

function AgentLab({task,setTask,tool,setTool,expression,setExpression,text,setText,documents,setDocuments,query,setQuery,result,run}) {
  const [geminiResult, setGeminiResult] = useState(null);
  const [geminiBusy, setGeminiBusy] = useState(false);
  const [geminiError, setGeminiError] = useState("");
  async function runGemini() {
    setGeminiBusy(true); setGeminiError(""); setGeminiResult(null);
    try {
      const data = await api("/api/agents/gemini-run", {method:"POST", body:JSON.stringify({
        task, expression, text, documents, query
      })});
      setGeminiResult(data);
    } catch (error) { setGeminiError(error.message); }
    finally { setGeminiBusy(false); }
  }
  return <section><PageHeading eyebrow="TOOL CALLING · PLAN → ACT → VERIFY" title="AI Agents Lab" desc="Compare a deterministic safe workflow with Gemini function calling over a strict local tool allowlist."/><div className="panel lab-panel"><label className="embedding-corpus-label">Agent task<input value={task} onChange={e=>setTask(e.target.value)}/></label><div className="rag-controls"><label>Tool selection<select value={tool} onChange={e=>setTool(e.target.value)}><option value="auto">Auto select</option><option value="calculator">Safe calculator</option><option value="text_inspector">Text inspector</option><option value="knowledge_retriever">Knowledge retriever</option></select></label><label>Arithmetic expression<input value={expression} onChange={e=>setExpression(e.target.value)}/></label><label>Text to inspect<input value={text} onChange={e=>setText(e.target.value)}/></label></div><details className="agent-optional"><summary>Knowledge retrieval inputs</summary><label className="embedding-corpus-label">Knowledge documents<textarea rows={4} value={documents} onChange={e=>setDocuments(e.target.value)}/></label><label className="embedding-corpus-label">Search query<input value={query} onChange={e=>setQuery(e.target.value)}/></label></details><div className="rag-controls"><button className="primary" onClick={run}>Run deterministic workflow <Play size={14}/></button><button className="primary" disabled={geminiBusy} onClick={runGemini}>{geminiBusy?"Running Gemini...":"Run Gemini tool agent"} <Sparkles size={14}/></button></div>{result&&<AgentResult data={result}/>}{geminiError&&<div className="error-banner" role="alert">{geminiError}</div>}{geminiResult&&<GeminiAgentResult data={geminiResult}/>}<div className="foundation-takeaway"><b>Safety boundary</b><p>Both modes can use only the built-in calculator, text inspector and supplied-document retriever. Gemini selects tools, but no arbitrary code, shell commands, filesystem, network or external side-effect tools are available. Gemini mode requires a backend API key.</p></div></div></section>;
}

function GeminiAgentResult({data}) {
  return <div className="result-card"><div className="result-head"><h3>Gemini agent result</h3><span className="pill">{data.tools_called.length} tool calls</span></div><div className="agent-timeline">{data.steps.map((step,i)=><article className="agent-step" key={i}><span>{String(i+1).padStart(2,"0")}</span><div><b>{step.stage}</b><p>{step.detail}</p></div></article>)}</div><div className="generated-text">{data.final_response}</div>{data.tool_results.map((item,i)=><div key={i}><h3>{item.tool.replaceAll("_"," ")} result</h3><pre className="rag-context">{JSON.stringify(item.result.tool_result,null,2)}</pre></div>)}<p className="muted">{data.safety_note}</p></div>;
}

function AgentResult({data}) {
  return <div className="result-card"><div className="result-head"><h3>Agent execution trace</h3><span className="pill">{data.selected_tool.replaceAll("_"," ")}</span></div><div className="agent-timeline">{data.steps.map((step,i)=><article className="agent-step" key={i}><span>{String(i+1).padStart(2,"0")}</span><div><b>{step.stage}</b><p>{step.detail}</p></div></article>)}</div><div className="generated-text">{data.final_response}</div><h3>Tool result</h3><pre className="rag-context">{JSON.stringify(data.tool_result,null,2)}</pre><p className="muted">{data.safety_note}</p></div>;
}

function RAGLab({documents,setDocuments,query,setQuery,chunkSize,setChunkSize,topK,setTopK,result,run,semanticResult,runSemantic}) {
  const [vectorId, setVectorId] = useState("transformer-notes-1");
  const [vectorText, setVectorText] = useState("Self-attention lets each token combine information from earlier tokens.");
  const [vectorValues, setVectorValues] = useState("[0.12, 0.48, 0.31, 0.09]");
  const [vectorQuery, setVectorQuery] = useState("[0.10, 0.50, 0.30, 0.08]");
  const [vectorResult, setVectorResult] = useState(null);
  const [vectorBusy, setVectorBusy] = useState(false);
  const [relevantSources, setRelevantSources] = useState("1");
  const [evaluationResult, setEvaluationResult] = useState(null);
  const [evaluationBusy, setEvaluationBusy] = useState(false);
  async function runEvaluation() {
    try {
      setEvaluationBusy(true);
      const labels = relevantSources.split(",").map(value => Number(value.trim())).filter(Number.isInteger);
      const data = await api("/api/rag/evaluate", { method: "POST", body: JSON.stringify({
        documents, query, relevant_sources: labels, chunk_size: chunkSize, top_k: topK
      })});
      setEvaluationResult(data);
    } catch (error) { setEvaluationResult({ error: error.message }); }
    finally { setEvaluationBusy(false); }
  }
  async function storeVector() {
    try {
      setVectorBusy(true);
      const data = await api("/api/vector-store/upsert", { method: "POST", body: JSON.stringify({
        document_id: vectorId, text: vectorText, vector: JSON.parse(vectorValues), metadata: { source: "RAG Lab" }
      })});
      setVectorResult(data);
    } catch (error) { setVectorResult({ error: error.message }); }
    finally { setVectorBusy(false); }
  }
  async function searchVectors() {
    try {
      setVectorBusy(true);
      const data = await api("/api/vector-store/search", { method: "POST", body: JSON.stringify({
        vector: JSON.parse(vectorQuery), top_k: 5
      })});
      setVectorResult(data);
    } catch (error) { setVectorResult({ error: error.message }); }
    finally { setVectorBusy(false); }
  }
  async function deleteVector() {
    try {
      setVectorBusy(true);
      const data = await api("/api/vector-store/delete", { method: "POST", body: JSON.stringify({ document_id: vectorId })});
      setVectorResult(data);
    } catch (error) { setVectorResult({ error: error.message }); }
    finally { setVectorBusy(false); }
  }
  return <section><PageHeading eyebrow="RETRIEVAL AUGMENTED GENERATION · SEARCH STAGE" title="RAG Lab" desc="Compare transparent keyword retrieval with Gemini semantic embeddings and source-grounded answer generation."/><div className="panel lab-panel"><label className="embedding-corpus-label">Knowledge documents · separate paragraphs with new lines<textarea rows={8} value={documents} onChange={e=>setDocuments(e.target.value)}/></label><div className="rag-controls"><label>Question<input value={query} onChange={e=>setQuery(e.target.value)}/></label><label>Chunk size · words<input type="number" min="10" max="120" value={chunkSize} onChange={e=>setChunkSize(Math.max(10,Math.min(120,Number(e.target.value)||10)))}/></label><label>Top-k passages<input type="number" min="1" max="5" value={topK} onChange={e=>setTopK(Math.max(1,Math.min(5,Number(e.target.value)||1)))}/></label><button className="primary" onClick={run}>Retrieve with TF-IDF <Play size={14}/></button><button className="primary" onClick={runSemantic}>Answer with Gemini <Sparkles size={14}/></button></div>{result&&<RAGResult data={result}/>} {semanticResult&&<SemanticRAGResult data={semanticResult}/>}<div className="rag-controls"><label>Known relevant source numbers · comma separated<input value={relevantSources} onChange={e=>setRelevantSources(e.target.value)} placeholder="1, 3"/></label><button className="primary" disabled={evaluationBusy} onClick={runEvaluation}>Evaluate retrieval quality</button></div>{evaluationResult&&<pre className="rag-context">{JSON.stringify(evaluationResult,null,2)}</pre>}<div className="foundation-takeaway"><b>RAG pipeline</b><p>Documents → chunking → embeddings → cosine retrieval → cited context → Gemini answer. Compare this semantic path with the transparent TF-IDF baseline above.</p></div><p className="disclaimer">TF-IDF retrieval runs locally. Gemini semantic retrieval and answer generation require GEMINI_API_KEY on the backend and may use API quota. The generated answer must be checked against its cited passages.</p></div>
    <div className="panel lab-panel"><PageHeading eyebrow="PERSISTENT EMBEDDING INDEX" title="Your Vector Store" desc="Save small embedding vectors to your account and retrieve the closest stored passages using cosine similarity."/><p className="disclaimer">Sign in first. This lightweight SQLite exact-search store is for learning and small collections. Enter vectors produced by an embedding model; this panel does not download one.</p><div className="rag-controls"><label>Document ID<input value={vectorId} maxLength={120} onChange={e=>setVectorId(e.target.value)}/></label><label>Document text<input value={vectorText} maxLength={12000} onChange={e=>setVectorText(e.target.value)}/></label><label>Embedding vector · JSON array<input value={vectorValues} onChange={e=>setVectorValues(e.target.value)}/></label><button className="primary" disabled={vectorBusy} onClick={storeVector}>Save / update vector</button><label>Search vector · JSON array<input value={vectorQuery} onChange={e=>setVectorQuery(e.target.value)}/></label><button className="primary" disabled={vectorBusy} onClick={searchVectors}>Search my vectors</button><button className="secondary" disabled={vectorBusy} onClick={deleteVector}>Delete this document</button></div>{vectorResult&&<pre className="rag-context">{JSON.stringify(vectorResult,null,2)}</pre>}</div>
  </section>;
}
function SemanticRAGResult({data}) {
  return <div className="result-card semantic-rag-result"><div className="result-head"><h3>Grounded answer</h3><span className="pill">Gemini semantic RAG</span></div><div className="generated-text semantic-answer">{data.answer}</div><div className="result-head"><h3>Retrieved source passages</h3><span className="pill">{data.chunk_count} chunks indexed</span></div>{data.sources.map(item=><article className="rag-result-card" key={item.id}><div className="result-head"><b>{item.id} · Source {item.source}</b><span className="pill">Cosine {item.score.toFixed(4)}</span></div><p>{item.text}</p></article>)}<p className="muted">Citations in answer: {data.citation_ids.length ? data.citation_ids.join(", ") : "No source IDs detected."}</p>{data.unknown_citations.length>0&&<p className="disclaimer">Warning: the answer contains source IDs that were not among the retrieved passages: {data.unknown_citations.join(", ")}</p>}<p className="disclaimer">{data.note}</p></div>;
}

function RAGResult({data}) {
  return <div className="result-card"><div className="result-head"><h3>Retrieved passages</h3><span className="pill">{data.chunk_count} chunks indexed</span></div>{data.results.map((item,i)=><article className="rag-result-card" key={item.id}><div className="result-head"><b>{item.id} · Source {item.source}</b><span className="pill">Similarity {item.score.toFixed(4)}</span></div><p>{item.text}</p><div className="rag-score-track"><i style={{width:item.score*100+"%"}}/></div></article>)}<div className="matrix-section"><h3>Context sent to a generator</h3><pre className="rag-context">{data.context || "No matching terms were found. Try a different question or add relevant documents."}</pre></div><p className="muted">{data.note}</p></div>;
}

function GenerativeAILab({corpus,setCorpus,prompt,setPrompt,maxTokens,setMaxTokens,temperature,setTemperature,topK,setTopK,topP,setTopP,result,run,tinySteps,setTinySteps,tinyResult,runTinyGPT}) {
  return <section><PageHeading eyebrow="AUTOREGRESSIVE TEXT GENERATION · SAMPLING" title="Generative AI Lab" desc="Compare a word-level bigram baseline with a genuinely trained miniature decoder-only Transformer."/><div className="panel lab-panel"><label className="embedding-corpus-label">Training corpus<textarea rows={5} value={corpus} onChange={e=>setCorpus(e.target.value)}/></label><div className="generation-controls"><label>Starting prompt<input value={prompt} onChange={e=>setPrompt(e.target.value)}/></label><label>New tokens<input type="number" min="1" max="50" value={maxTokens} onChange={e=>setMaxTokens(Math.max(1,Math.min(50,Number(e.target.value)||1)))}/></label><label>Temperature <b>{Number(temperature).toFixed(2)}</b><input type="range" min="0.1" max="2.5" step="0.05" value={temperature} onChange={e=>setTemperature(Number(e.target.value))}/></label><label>Top-k<input type="number" min="1" max="20" value={topK} onChange={e=>setTopK(Math.max(1,Math.min(20,Number(e.target.value)||1)))}/></label><label>Top-p <b>{Number(topP).toFixed(2)}</b><input type="range" min="0.1" max="1" step="0.05" value={topP} onChange={e=>setTopP(Number(e.target.value))}/></label><button className="primary" onClick={run}>Generate with bigram <Play size={14}/></button></div>{result&&<GenerationResult data={result}/>}<div className="foundation-takeaway"><b>Bigram baseline</b><p>A word-level next-token model estimates the next word from the previous word. It is a useful sampling baseline, but it does not use Transformer attention.</p></div><p className="disclaimer">The bigram model is not an LLM or GPT.</p></div><div className="panel lab-panel tiny-gpt-panel"><div className="panel-heading"><div><span className="eyebrow">TRAINABLE DECODER-ONLY TRANSFORMER · NUMPY</span><h2>Tiny GPT — Train from Scratch</h2></div><span className="pill">LEARNED WEIGHTS</span></div><p className="muted">Train a small one-block causal Transformer on the same character corpus. It learns token embeddings, positional embeddings, causal self-attention and a feed-forward layer using backpropagation and Adam.</p><label>Training steps<input type="number" min="20" max="500" value={tinySteps} onChange={e=>setTinySteps(Math.max(20,Math.min(500,Number(e.target.value)||20)))}/></label><button className="primary" onClick={runTinyGPT}>Train Tiny GPT and generate <BrainCircuit size={14}/></button>{tinyResult&&<TinyGPTResult data={tinyResult}/>}<p className="disclaimer">This is a genuinely trained miniature model, not a pretrained GPT. It trains per request on your small corpus; model weights are not saved between requests.</p></div></section>;
}

function TinyGPTResult({data}) {
  return <div className="result-card tiny-gpt-result"><div className="generated-text">{data.generated_text}</div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{data.initial_loss.toFixed(3)}</h3><p>Before training</p></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{data.final_loss.toFixed(3)}</h3><p>After {data.training_steps} updates</p></div><div className="attention-focus-card"><small>PARAMETERS</small><h3>{data.learned_parameters.toLocaleString()}</h3><p>Learned weights</p></div></div><h3>Training loss trace</h3><div className="tiny-loss-list">{data.loss_history.map(item=><div key={item.step}><span>Step {item.step}</span><i><b style={{width:Math.max(2,Math.min(100,item.loss/data.initial_loss*100))+"%"}}/></i><strong>{item.loss.toFixed(3)}</strong></div>)}</div><p className="muted">{data.architecture}</p><p className="disclaimer">{data.note}</p></div>;
}

function GenerationResult({data}) {
  return <div className="result-card"><span className="eyebrow">GENERATED OUTPUT</span><div className="generated-text">{data.generated_text}</div><div className="attention-focus-grid"><div className="attention-focus-card"><small>VOCABULARY</small><h3>{data.vocabulary_size}</h3><p>Unique training tokens</p></div><div className="attention-focus-card"><small>TEMPERATURE</small><h3>{data.settings.temperature.toFixed(2)}</h3><p>Sampling randomness</p></div><div className="attention-focus-card"><small>GENERATED</small><h3>{data.settings.max_tokens}</h3><p>New tokens sampled</p></div></div><h3>Step-by-step token sampling</h3><div className="generation-steps">{data.steps.map(step=><article key={step.step} className="generation-step"><div><small>STEP {step.step} · CONTEXT: {step.context}</small><b>Selected: {step.chosen}</b></div><div className="generation-candidates">{step.candidates.map(candidate=><span key={candidate.token}>{candidate.token} <b>{(candidate.probability*100).toFixed(1)}%</b></span>)}</div></article>)}</div><p className="muted">{data.note}</p></div>;
}



function GANLab({markLesson}) {
  const [steps,setSteps]=useState(2000);
  const [batchSize,setBatchSize]=useState(64);
  const [learningRate,setLearningRate]=useState(0.005);
  const [result,setResult]=useState(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  async function train(){
    setBusy(true);setError("");setResult(null);
    try{
      const data=await api("/api/generative/toy-gan",{method:"POST",body:JSON.stringify({
        steps:Number(steps),batch_size:Number(batchSize),learning_rate:Number(learningRate),seed:42
      })});
      setResult(data);
      await markLesson("gan-toy",true);
    }catch(e){setError(e.message);}
    finally{setBusy(false);}
  }
  return <section><PageHeading eyebrow="GENERATIVE MODELS · ADVERSARIAL TRAINING" title="Toy GAN Lab" desc="Train a small generator and discriminator that compete to match a one-dimensional synthetic data distribution."/><div className="panel lab-panel"><div className="architecture-intro"><div><span className="eyebrow">THE ADVERSARIAL GAME</span><h2>Generator vs Discriminator</h2><p>The generator transforms random noise into samples. The discriminator tries to distinguish generated samples from real samples. Both models update against each other.</p></div><span className="pill">1D GAUSSIAN DEMO</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>GENERATOR G</small><h3>Noise → sample</h3><p>Learned scale and bias</p></div><div className="attention-focus-card"><small>DISCRIMINATOR D</small><h3>Real / fake</h3><p>Quadratic-logit classifier</p></div><div className="attention-focus-card"><small>OBJECTIVE</small><h3>Adversarial loss</h3><p>G tries to fool D</p></div></div><div className="deep-controls"><label>Training steps<input type="number" min="100" max="5000" step="100" value={steps} onChange={e=>setSteps(Math.max(100,Math.min(5000,Number(e.target.value)||100)))}/></label><label>Batch size<input type="number" min="8" max="256" step="8" value={batchSize} onChange={e=>setBatchSize(Math.max(8,Math.min(256,Number(e.target.value)||8)))}/></label><label>Learning rate<input type="number" min="0.0001" max="0.05" step="0.001" value={learningRate} onChange={e=>setLearningRate(Math.max(0.0001,Math.min(0.05,Number(e.target.value)||0.0001)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training adversarial game...":"Train toy GAN"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>Adversarial training results</h3><span className="pill">{result.steps.toLocaleString()} steps</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>REAL DATA</small><h3>μ {result.real_distribution.mean.toFixed(3)}</h3><p>σ {result.real_distribution.std.toFixed(3)}</p></div><div className="attention-focus-card"><small>GENERATED DATA</small><h3>μ {result.generated_distribution.mean.toFixed(3)}</h3><p>σ {result.generated_distribution.std.toFixed(3)}</p></div><div className="attention-focus-card"><small>GENERATOR</small><h3>Scale {result.generated_distribution.scale.toFixed(3)}</h3><p>Bias {result.generated_distribution.bias.toFixed(3)}</p></div></div><h3>Loss history</h3><div className="table-scroll"><table><thead><tr><th>Step</th><th>Discriminator loss</th><th>Generator loss</th></tr></thead><tbody>{result.loss_history.map(row=><tr key={row.step}><td>{row.step}</td><td>{row.discriminator_loss.toFixed(4)}</td><td>{row.generator_loss.toFixed(4)}</td></tr>)}</tbody></table></div><p className="muted">{result.note}</p></div>}<div className="foundation-takeaway"><b>Model boundary</b><p>This is a one-dimensional teaching GAN with an affine generator and a small discriminator. It demonstrates adversarial optimization, not image generation or a production GAN architecture.</p></div></div></section>;
}

function DiffusionLab({markLesson}) {
  const [samples,setSamples]=useState("[0.1, 0.3, 0.8, -0.4, 0.6, -0.1, 0.2, 0.9]");
  const [timesteps,setTimesteps]=useState(12);
  const [betaStart,setBetaStart]=useState(0.0001);
  const [betaEnd,setBetaEnd]=useState(0.02);
  const [result,setResult]=useState(null);
  const [selected,setSelected]=useState(1);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const [trainSteps,setTrainSteps]=useState(3000);
  const [trainResult,setTrainResult]=useState(null);
  const [trainBusy,setTrainBusy]=useState(false);
  const [trainError,setTrainError]=useState("");
  async function run(){
    setBusy(true);setError("");setResult(null);
    try{
      const values=JSON.parse(samples);
      if(!Array.isArray(values))throw new Error("Enter the original samples as a JSON number array.");
      const data=await api("/api/generative/diffusion-forward",{method:"POST",body:JSON.stringify({
        samples:values,timesteps:Number(timesteps),beta_start:Number(betaStart),beta_end:Number(betaEnd),seed:42
      })});
      setResult(data);setSelected(1);
      await markLesson("diffusion-forward",true);
    }catch(e){setError(e.message||"Enter valid sample values.");}
    finally{setBusy(false);}
  }
  async function trainDenoiser(){
    setTrainBusy(true);setTrainError("");setTrainResult(null);
    try{
      const data=await api("/api/generative/diffusion-train",{method:"POST",body:JSON.stringify({
        steps:Number(trainSteps),timesteps:Math.max(4,Number(timesteps)),batch_size:64,learning_rate:0.01,seed:42
      })});
      setTrainResult(data);
      await markLesson("diffusion-denoiser",true);
    }catch(e){setTrainError(e.message);}
    finally{setTrainBusy(false);}
  }
  const step=result?.trajectory?.[Math.max(0,Math.min((result?.timesteps||1)-1,selected-1))];
  return <section><PageHeading eyebrow="GENERATIVE MODELS · DDPM FORWARD PROCESS" title="Diffusion Lab" desc="Watch a clean signal gradually become noisy as the diffusion timestep increases. Adjust the noise schedule and inspect each step."/><div className="panel lab-panel"><label className="embedding-corpus-label">Original 1D sample values · JSON array<textarea rows={3} value={samples} onChange={e=>{setSamples(e.target.value);setResult(null);}}/></label><div className="generation-controls"><label>Timesteps<input type="number" min="2" max="50" value={timesteps} onChange={e=>setTimesteps(Math.max(2,Math.min(50,Number(e.target.value)||2)))}/></label><label>Beta start<input type="number" min="0.00001" max="0.5" step="0.0001" value={betaStart} onChange={e=>setBetaStart(Number(e.target.value))}/></label><label>Beta end<input type="number" min="0.0001" max="0.9" step="0.001" value={betaEnd} onChange={e=>setBetaEnd(Number(e.target.value))}/></label><button className="primary" disabled={busy} onClick={run}>{busy?"Creating trajectory...":"Run forward diffusion"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>Noise trajectory</h3><span className="pill">{result.timesteps} timesteps</span></div><label className="diffusion-step-control">Inspect timestep {selected} / {result.timesteps}<input type="range" min="1" max={result.timesteps} step="1" value={selected} onChange={e=>setSelected(Number(e.target.value))}/></label><div className="attention-focus-grid"><div className="attention-focus-card"><small>SIGNAL SCALE √ᾱₜ</small><h3>{step.signal_scale.toFixed(4)}</h3><p>How much of the original signal remains</p></div><div className="attention-focus-card"><small>NOISE SCALE √(1−ᾱₜ)</small><h3>{step.noise_scale.toFixed(4)}</h3><p>How much Gaussian noise is mixed in</p></div><div className="attention-focus-card"><small>BETA βₜ</small><h3>{step.beta.toFixed(5)}</h3><p>Noise added at this step</p></div></div><h3>Original vs noisy values</h3><div className="table-scroll"><table><thead><tr><th>Index</th><th>Original x₀</th><th>Noisy xₜ</th><th>Difference</th></tr></thead><tbody>{result.original.map((value,i)=><tr key={i}><td>{i}</td><td>{value.toFixed(4)}</td><td>{step.values[i].toFixed(4)}</td><td>{(step.values[i]-value).toFixed(4)}</td></tr>)}</tbody></table></div><p className="muted">xₜ = √ᾱₜ x₀ + √(1−ᾱₜ) ε, where ε is Gaussian noise. A fixed seed makes this demonstration reproducible.</p><p className="disclaimer">{result.note}</p></div>}<div className="panel lab-panel diffusion-train-panel"><span className="eyebrow">LEARNED REVERSE PROCESS · TOY 1D MODEL</span><h2>Train a noise-prediction network</h2><p>Train a tiny NumPy MLP to predict the noise added at a random timestep, then use its predictions for reverse sampling from a one-dimensional Gaussian distribution.</p><label>Training steps<input type="number" min="500" max="10000" step="500" value={trainSteps} onChange={e=>setTrainSteps(Math.max(500,Math.min(10000,Number(e.target.value)||500)))}/></label><button className="primary" disabled={trainBusy} onClick={trainDenoiser}>{trainBusy?"Training denoiser...":"Train denoiser and sample"} <Play size={14}/></button>{trainError&&<div className="error-banner" role="alert">{trainError}</div>}{trainResult&&<div className="result-card"><div className="result-head"><h3>Reverse sampling results</h3><span className="pill">{trainResult.training_steps.toLocaleString()} training steps</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>NOISE PREDICTION MSE</small><h3>{trainResult.final_noise_prediction_mse.toFixed(4)}</h3><p>Last training batch</p></div><div className="attention-focus-card"><small>GENERATED MEAN</small><h3>{trainResult.generated_distribution.mean.toFixed(3)}</h3><p>Target mean {trainResult.target_distribution.mean.toFixed(2)}</p></div><div className="attention-focus-card"><small>GENERATED STD</small><h3>{trainResult.generated_distribution.std.toFixed(3)}</h3><p>Target std {trainResult.target_distribution.std.toFixed(2)}</p></div></div><div className="table-scroll"><table><thead><tr><th>Training step</th><th>Noise prediction MSE</th></tr></thead><tbody>{trainResult.loss_history.map(row=><tr key={row.step}><td>{row.step}</td><td>{row.noise_prediction_mse.toFixed(5)}</td></tr>)}</tbody></table></div><p className="muted">{trainResult.note}</p></div>}</div><div className="foundation-takeaway"><b>Model boundary</b><p>The forward process is a mathematical noising schedule. The second experiment trains a small 1D noise predictor and runs reverse sampling; neither experiment is an image-generation model.</p></div></div></section>;
}

function EmbeddingsLab({corpus,setCorpus,windowSize,setWindowSize,dimension,setDimension,focusWord,setFocusWord,result,run}) {
  return <section><PageHeading eyebrow="DISTRIBUTIONAL SEMANTICS · NUMPY" title="Embeddings Lab" desc="Build word vectors from your own small corpus. Inspect co-occurrence counts, PPMI, SVD embeddings and cosine similarity."/><div className="panel lab-panel"><label className="embedding-corpus-label">Training corpus<textarea rows={5} value={corpus} onChange={e=>setCorpus(e.target.value)}/></label><div className="deep-controls"><label>Context window<input type="number" min="1" max="4" value={windowSize} onChange={e=>setWindowSize(Math.max(1,Math.min(4,Number(e.target.value)||1)))}/></label><label>Vector dimensions<input type="number" min="2" max="16" value={dimension} onChange={e=>setDimension(Math.max(2,Math.min(16,Number(e.target.value)||2)))}/></label><label>Focus word<input value={focusWord} onChange={e=>setFocusWord(e.target.value.toLowerCase())}/></label><button className="primary" onClick={run}>Build embeddings <Play size={14}/></button></div>{result&&<EmbeddingsResult data={result}/>}<p className="disclaimer">Method: co-occurrence counts → PPMI weighting → truncated SVD → cosine similarity. This is a real count-based embedding method, not Word2Vec or a pretrained model.</p></div></section>;
}

function EmbeddingsResult({data}) {
  const max=Math.max(1,...data.cooccurrence_matrix.flat());
  return <div className="result-card"><div className="result-head"><h3>Corpus vocabulary</h3><span className="pill">{data.words.length} words · {data.dimension}D</span></div><div className="embedding-word-list">{data.words.map(word=><span key={word} className={word===data.focus_word?"embedding-word active":"embedding-word"}>{word}</span>)}</div><div className="attention-focus-grid"><div className="attention-focus-card"><small>METHOD</small><h3>PPMI + SVD</h3><p>Count-based vector construction</p></div><div className="attention-focus-card"><small>WINDOW</small><h3>{data.window_size}</h3><p>Context radius</p></div><div className="attention-focus-card"><small>DIMENSIONS</small><h3>{data.dimension}</h3><p>Vector length</p></div></div><div className="matrix-section"><h3>Co-occurrence matrix</h3><div className="table-scroll"><table><thead><tr><th>Word</th>{data.words.map(word=><th key={word}>{word}</th>)}</tr></thead><tbody>{data.cooccurrence_matrix.map((row,i)=><tr key={data.words[i]}><th>{data.words[i]}</th>{row.map((v,j)=><td key={j} style={{background:"rgba(42,174,221,"+(.06+.48*v/max)+")"}}>{v.toFixed(2)}</td>)}</tr>)}</tbody></table></div></div><div className="matrix-section"><h3>Nearest words to “{data.focus_word}”</h3>{data.nearest_neighbors.map(item=><div className="attention-weight-row" key={item.word}><span className="attention-weight-token">{item.word}</span><div className="attention-weight-track"><i style={{width:Math.max(0,item.similarity)*100+"%"}}/></div><b>{item.similarity.toFixed(4)}</b></div>)}</div><div className="matrix-section"><h3>Learned vector values</h3><div className="table-scroll"><table><thead><tr><th>Word</th>{Array.from({length:data.dimension},(_,i)=><th key={i}>d{i+1}</th>)}</tr></thead><tbody>{data.embeddings.map((row,i)=><tr key={data.words[i]}><th>{data.words[i]}</th>{row.map((v,j)=><td key={j}>{v.toFixed(3)}</td>)}</tr>)}</tbody></table></div></div><p className="muted">{data.note}</p></div>;
}

function MachineLearningLab({regressionX,setRegressionX,regressionY,setRegressionY,regressionResult,runRegression,clusterPoints,setClusterPoints,clusterK,setClusterK,clusterIterations,setClusterIterations,clusterResult,runKMeans,classificationFeatures,setClassificationFeatures,classificationLabels,setClassificationLabels,classificationEpochs,setClassificationEpochs,classificationResult,runClassification}) {
  const [mode,setMode]=useState("regression");
  return <section><PageHeading eyebrow="CLASSICAL MACHINE LEARNING · NUMPY" title="Machine Learning Lab" desc="Compare a supervised regression model with unsupervised K-means clustering. Train models on small datasets and inspect their outputs."/><div className="architecture-switcher"><button className={mode==="regression"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("regression")}>Linear Regression</button><button className={mode==="kmeans"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("kmeans")}>K-means Clustering</button><button className={mode==="classification"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("classification")}>Logistic Classification</button></div>{mode==="regression"&&<div className="panel lab-panel"><h2>Fit a line to your data</h2><div className="field-grid"><label>Feature values (x) · JSON array<textarea rows={3} value={regressionX} onChange={e=>{setRegressionX(e.target.value);}}/></label><label>Target values (y) · JSON array<textarea rows={3} value={regressionY} onChange={e=>{setRegressionY(e.target.value);}}/></label></div><div className="actions"><button className="primary" onClick={runRegression}>Train linear regression</button><button className="secondary" onClick={()=>{setRegressionX("[1, 2, 3, 4, 5]");setRegressionY("[2, 4, 5, 4, 5]");}}>Reset sample data</button></div>{regressionResult&&<RegressionResult data={regressionResult}/>}<p className="disclaimer">Least-squares linear regression is a supervised classical ML model, not a neural network or GPT.</p></div>}{mode==="classification"&&<div className="panel lab-panel"><h2>Train a binary classifier</h2><div className="field-grid"><label>2D feature points · JSON<textarea rows={5} value={classificationFeatures} onChange={e=>setClassificationFeatures(e.target.value)}/></label><label>Binary labels · JSON array<textarea rows={5} value={classificationLabels} onChange={e=>setClassificationLabels(e.target.value)}/></label></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="10000" step="100" value={classificationEpochs} onChange={e=>setClassificationEpochs(Math.max(100,Math.min(10000,Number(e.target.value)||100)))}/></label><button className="primary" onClick={runClassification}>Train logistic regression <Play size={14}/></button></div>{classificationResult&&<LogisticRegressionResult data={classificationResult}/>}<p className="disclaimer">This is supervised binary classification with sigmoid probabilities and binary cross-entropy. It is a classical ML model, not a neural network.</p></div>}{mode==="kmeans"&&<div className="panel lab-panel"><h2>Discover groups in 2D data</h2><label className="embedding-corpus-label">Points · JSON array of [x, y] pairs<textarea rows={5} value={clusterPoints} onChange={e=>setClusterPoints(e.target.value)}/></label><div className="deep-controls"><label>Number of clusters (k)<input type="number" min="2" max="6" value={clusterK} onChange={e=>setClusterK(Math.max(2,Math.min(6,Number(e.target.value)||2)))}/></label><label>Maximum iterations<input type="number" min="1" max="100" value={clusterIterations} onChange={e=>setClusterIterations(Math.max(1,Math.min(100,Number(e.target.value)||1)))}/></label><button className="primary" onClick={runKMeans}>Run K-means <Play size={14}/></button></div>{clusterResult&&<KMeansResult data={clusterResult}/>}<p className="disclaimer">K-means is an unsupervised algorithm. It groups points by distance to learned centroids; cluster IDs do not represent ranked categories.</p></div>}</section>;
}

function LogisticRegressionResult({data}) {
  const xs=data.features.map(p=>p[0]), ys=data.features.map(p=>p[1]), minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys), maxY=Math.max(...ys);
  const px=x=>30+(x-minX)/(maxX-minX||1)*440, py=y=>220-(y-minY)/(maxY-minY||1)*190;
  const w=data.weights,b=data.bias,m=data.feature_mean,s=data.feature_scale;
  let boundary=null;
  if(Math.abs(w[1])>1e-6){const y1=m[1]+s[1]*(-(w[0]*(minX-m[0])/s[0]+b)/w[1]);const y2=m[1]+s[1]*(-(w[0]*(maxX-m[0])/s[0]+b)/w[1]);boundary={x1:px(minX),y1:py(y1),x2:px(maxX),y2:py(y2)};}
  else if(Math.abs(w[0])>1e-6){const x=m[0]+s[0]*(-b/w[0]);boundary={x1:px(x),y1:20,x2:px(x),y2:220};}
  return <div className="result-card"><div className="attention-focus-grid"><div className="attention-focus-card"><small>ACCURACY</small><h3>{(data.accuracy*100).toFixed(1)}%</h3><p>Training set</p></div><div className="attention-focus-card"><small>BINARY CROSS-ENTROPY</small><h3>{data.final_loss.toFixed(4)}</h3><p>Final loss</p></div><div className="attention-focus-card"><small>EPOCHS</small><h3>{data.epochs.toLocaleString()}</h3><p>Gradient updates</p></div></div><div className="matrix-section"><h3>Two-feature classification plot</h3><svg viewBox="0 0 500 250" role="img" aria-label="Binary logistic regression classification points and decision boundary" style={{width:"100%",maxWidth:650,display:"block"}}><line x1="30" y1="220" x2="470" y2="220" stroke="currentColor" opacity=".4"/><line x1="30" y1="20" x2="30" y2="220" stroke="currentColor" opacity=".4"/>{boundary&&<line x1={boundary.x1} y1={boundary.y1} x2={boundary.x2} y2={boundary.y2} stroke="#fbbf24" strokeWidth="2.5" strokeDasharray="7 5"/>}{data.features.map((p,i)=><circle key={i} cx={px(p[0])} cy={py(p[1])} r="7" fill={data.labels[i]===1?"#37b8e8":"#a78bfa"} stroke={data.predictions[i]===data.labels[i]?"#d8e7f5":"#fb7185"} strokeWidth="2"/> )}</svg><p className="muted">Purple: class 0 · Blue: class 1 · Dashed line: estimated 0.5 decision boundary · Red outline: incorrect prediction</p></div><div className="matrix-section"><h3>Predictions</h3><div className="table-scroll"><table><thead><tr><th>Features</th><th>Actual</th><th>Probability of class 1</th><th>Predicted</th></tr></thead><tbody>{data.features.map((p,i)=><tr key={i}><td>{JSON.stringify(p)}</td><td>{data.labels[i]}</td><td>{data.probabilities[i].toFixed(4)}</td><td>{data.predictions[i]}</td></tr>)}</tbody></table></div></div><p className="muted">{data.note}</p></div>;
}

function KMeansResult({data}) {
  const xs=data.points.map(p=>p[0]), ys=data.points.map(p=>p[1]), minX=Math.min(...xs,...data.centroids.map(p=>p[0])), maxX=Math.max(...xs,...data.centroids.map(p=>p[0])), minY=Math.min(...ys,...data.centroids.map(p=>p[1])), maxY=Math.max(...ys,...data.centroids.map(p=>p[1]));
  const px=x=>30+(x-minX)/(maxX-minX||1)*440, py=y=>220-(y-minY)/(maxY-minY||1)*190, colors=["#37b8e8","#a78bfa","#4ade80","#fbbf24","#fb7185","#22d3ee"];
  return <div className="result-card"><div className="attention-focus-grid"><div className="attention-focus-card"><small>CLUSTERS</small><h3>{data.k}</h3><p>Requested groups</p></div><div className="attention-focus-card"><small>ITERATIONS</small><h3>{data.iterations}</h3><p>Until convergence or limit</p></div><div className="attention-focus-card"><small>INERTIA</small><h3>{data.inertia.toFixed(4)}</h3><p>Within-cluster squared distance</p></div></div><div className="matrix-section"><h3>Cluster assignments and centroids</h3><svg viewBox="0 0 500 250" role="img" aria-label="K-means scatter plot with coloured clusters and centroids" style={{width:"100%",maxWidth:650,display:"block"}}><line x1="30" y1="220" x2="470" y2="220" stroke="currentColor" opacity=".4"/><line x1="30" y1="20" x2="30" y2="220" stroke="currentColor" opacity=".4"/>{data.points.map((p,i)=><circle key={i} cx={px(p[0])} cy={py(p[1])} r="6" fill={colors[data.labels[i]%colors.length]}/>)}{data.centroids.map((p,i)=><g key={i}><circle cx={px(p[0])} cy={py(p[1])} r="10" fill={colors[i%colors.length]} stroke="white" strokeWidth="2"/><text x={px(p[0])+12} y={py(p[1])-10} fill="currentColor" fontSize="10">C{i+1}</text></g>)}</svg><div className="cluster-legend">{data.centroids.map((p,i)=><span key={i}><i style={{background:colors[i%colors.length]}}/>Cluster {i+1}: ({p[0].toFixed(2)}, {p[1].toFixed(2)})</span>)}</div></div><div className="matrix-section"><h3>Inertia by iteration</h3><div className="attention-weight-list">{data.inertia_history.map(row=><div className="attention-weight-row" key={row.iteration}><span className="attention-weight-token">Iteration {row.iteration}</span><div className="attention-weight-track"><i style={{width:(row.inertia/Math.max(data.inertia_history[0].inertia,1e-9))*100+"%"}}/></div><b>{row.inertia.toFixed(3)}</b></div>)}</div></div><p className="muted">{data.note}</p></div>;
}

const dlArchitectures = [
  {name:"ANN / MLP",purpose:"Dense neural networks learn mappings from fixed-size input features to outputs.",stages:[["Input layer","Receives a fixed-length feature vector. Each feature is represented by one numeric input."],["Dense layers","Each neuron computes a weighted sum plus a bias and passes it forward."],["Activation functions","ReLU, sigmoid or other nonlinear functions let the network learn nonlinear relationships."],["Output layer","Produces a regression value, class scores or another task-specific output."]]},
  {name:"CNN",purpose:"Convolutional neural networks exploit local spatial patterns and shared filters, especially in images.",stages:[["Image tensor","The input is represented by height, width and channel dimensions."],["Convolution","Learned kernels slide over local regions and produce feature maps."],["Activation and pooling","Nonlinear activations and optional pooling transform feature maps and reduce spatial size."],["Classifier / head","Later layers combine extracted features to produce task outputs."]]},
  {name:"RNN",purpose:"Recurrent neural networks process sequences while carrying a hidden state from one time step to the next.",stages:[["Sequence input","Tokens or observations arrive in order, one step at a time."],["Recurrent cell","The cell combines the current input with the previous hidden state."],["Hidden state","A compact state carries information from earlier sequence positions."],["Output","The model can produce a prediction at each step or after the sequence."]]},
  {name:"LSTM",purpose:"Long Short-Term Memory networks add a cell state and gates to help preserve useful information over longer sequences.",stages:[["Forget gate","Chooses which information in the previous cell state should be removed."],["Input gate","Controls which new candidate information is written into the cell state."],["Cell state update","Combines retained memory with selected new information."],["Output gate","Controls how the cell state contributes to the new hidden state."]]},
  {name:"GRU",purpose:"Gated Recurrent Units use update and reset gates with a simpler state structure than LSTM.",stages:[["Update gate","Balances retaining the previous hidden state and accepting new information."],["Reset gate","Controls how much previous state contributes to the candidate state."],["Candidate state","Creates a proposed updated representation from current input and gated history."],["New hidden state","Combines old and candidate states using the update gate."]]},
  {name:"Autoencoder",purpose:"An autoencoder learns to compress an input into a latent representation and reconstruct it.",stages:[["Input","Receives the original data, such as an image or feature vector."],["Encoder","Maps the input into a lower-dimensional latent representation."],["Latent space","Stores a compressed representation that should retain useful information."],["Decoder and reconstruction","Maps the latent vector back to input space; training often minimizes reconstruction loss."]]},
  {name:"GAN",purpose:"A Generative Adversarial Network trains a generator and discriminator in a competitive objective.",stages:[["Noise input","A latent noise vector provides a source of variation."],["Generator","Transforms noise into a synthetic sample."],["Discriminator","Learns to distinguish real training samples from generated samples."],["Adversarial training","The two networks improve through alternating or combined optimization objectives."]]},
  {name:"Diffusion",purpose:"Diffusion models learn to reverse a gradual noising process to generate samples.",stages:[["Forward noising","A schedule gradually adds noise to training examples."],["Timestep conditioning","The denoising network receives information about the current noise level."],["Denoiser","Predicts noise or a related target from the noisy sample."],["Reverse sampling","Repeated denoising steps transform noise into a generated sample."]]}
];

function DeepLearningLab({epochs,setEpochs,learningRate,setLearningRate,result,run,markLesson}) {
  const [mode,setMode]=useState("xor");
  const [architecture,setArchitecture]=useState(0);
  const [stage,setStage]=useState(0);
  const selected=dlArchitectures[architecture];
  return <section><PageHeading eyebrow="NEURAL NETWORKS · ARCHITECTURE AND TRAINING" title="Deep Learning Lab" desc="Train a small neural network from scratch and explore how major deep-learning architectures process information."/><div className="architecture-switcher"><button className={mode==="xor"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("xor")}>Train an MLP</button><button className={mode==="architectures"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("architectures")}>Architecture explorer</button><button className={mode==="cnn"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("cnn")}>Train a CNN</button><button className={mode==="rnn"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("rnn")}>Train an RNN</button><button className={mode==="lstm"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("lstm")}>Train an LSTM</button><button className={mode==="gru"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("gru")}>Train a GRU</button><button className={mode==="autoencoder"?"architecture-choice active":"architecture-choice"} onClick={()=>setMode("autoencoder")}>Train an autoencoder</button></div>{mode==="xor"?<div className="panel lab-panel"><div className="deep-learning-intro"><div><span className="eyebrow">NETWORK ARCHITECTURE</span><h2>2 → 4 → 1</h2><p>Two input features, four hidden sigmoid neurons and one sigmoid output neuron.</p></div><div className="xor-truth"><b>XOR truth table</b><div className="table-scroll"><table><thead><tr><th>x₁</th><th>x₂</th><th>Target</th></tr></thead><tbody>{[[0,0,0],[0,1,1],[1,0,1],[1,1,0]].map(row=><tr key={row.join("")}>{row.map((v,i)=><td key={i}>{v}</td>)}</tr>)}</tbody></table></div></div></div><div className="deep-controls"><label>Training epochs <input type="number" min="100" max="10000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(10000,Number(e.target.value)||100)))}/></label><label>Learning rate <input type="number" min="0.01" max="5" step="0.05" value={learningRate} onChange={e=>setLearningRate(Math.max(.01,Math.min(5,Number(e.target.value)||.8)))}/></label><button className="primary" onClick={run}>Train neural network <Play size={14}/></button></div>{result&&<XorTrainingResult data={result}/>}<p className="disclaimer">The network is initialized with deterministic random weights and trained in the backend using NumPy gradient descent and backpropagation. No pretrained weights are used.</p></div>:mode==="cnn"?<CNNTrainingPanel markLesson={markLesson}/>:mode==="rnn"?<RNNTrainingPanel markLesson={markLesson}/>:mode==="lstm"?<LSTMTrainingPanel markLesson={markLesson}/>:mode==="gru"?<GRUTrainingPanel markLesson={markLesson}/>:mode==="autoencoder"?<AutoencoderTrainingPanel markLesson={markLesson}/> :<div className="deep-architecture-explorer"><div className="architecture-switcher">{dlArchitectures.map((item,i)=><button key={item.name} className={architecture===i?"architecture-choice active":"architecture-choice"} onClick={()=>{setArchitecture(i);setStage(0);}}>{item.name}</button>)}</div><div className="architecture-intro"><div><span className="eyebrow">ARCHITECTURE FAMILY</span><h2>{selected.name}</h2><p>{selected.purpose}</p></div><span className="pill">{selected.stages.length} stages</span></div><div className="architecture-flow-layout"><div className="architecture-flow"><div className="architecture-endpoint"><small>INPUT</small><b>{selected.name==="CNN"?"Image / spatial tensor":selected.name==="RNN"||selected.name==="LSTM"||selected.name==="GRU"?"Ordered sequence":"Features or latent input"}</b></div>{selected.stages.map((item,i)=><div className="architecture-flow-step" key={item[0]}><div className="architecture-arrow">↓</div><button className={stage===i?"architecture-node selected":"architecture-node"} onClick={()=>setStage(i)}><span>{String(i+1).padStart(2,"0")}</span><b>{item[0]}</b><small>{stage===i?"SELECTED · INSPECT DETAILS":"SELECT TO INSPECT"}</small></button></div>)}<div className="architecture-arrow">↓</div><div className="architecture-endpoint output"><small>OUTPUT</small><b>{selected.name==="Autoencoder"?"Reconstruction":selected.name==="GAN"||selected.name==="Diffusion"?"Generated sample":"Task-specific prediction"}</b></div></div><aside className="architecture-detail panel"><span className="eyebrow">STAGE {stage+1} / {selected.stages.length}</span><h2>{selected.stages[stage][0]}</h2><p>{selected.stages[stage][1]}</p><div className="architecture-detail-controls"><button className="secondary" disabled={stage===0} onClick={()=>setStage(v=>v-1)}>Previous</button><button className="primary" disabled={stage===selected.stages.length-1} onClick={()=>setStage(v=>v+1)}>Next stage <ChevronRight size={14}/></button></div><p className="disclaimer">Conceptual learning diagram. The CNN, RNN, LSTM and GRU have separate numerical training labs; GAN and diffusion remain architecture explainers.</p></aside></div></div>}</section>;
}





function LSTMTrainingPanel({markLesson}) {
  const [epochs,setEpochs]=useState(3000);
  const [learningRate,setLearningRate]=useState(0.08);
  const [result,setResult]=useState(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const samples=useMemo(()=>{
    const sequences=[],labels=[];
    for(let value=0;value<16;value++){
      sequences.push(Array.from({length:4},(_,step)=>[(value>>step)&1]));
      labels.push(value===0?0:1);
    }
    return {sequences,labels};
  },[]);
  async function train(){
    setBusy(true);setError("");setResult(null);
    try{
      const data=await api("/api/deep-learning/lstm",{method:"POST",body:JSON.stringify({
        sequences:samples.sequences,labels:samples.labels,epochs,learning_rate:learningRate,hidden_size:8,seed:42
      })});
      setResult(data);
      await markLesson("deep-learning-lstm",true);
    }catch(e){setError(e.message);}
    finally{setBusy(false);}
  }
  return <div className="panel lab-panel"><span className="eyebrow">LONG SHORT-TERM MEMORY · GATED RECURRENCE</span><h2>Learn to remember sequence information</h2><p>Train an LSTM on sixteen short binary sequences. The task is to predict whether any time step contains a 1. Unlike a vanilla RNN, the LSTM uses input, forget and output gates plus a cell state.</p><div className="attention-focus-grid"><div className="attention-focus-card"><small>INPUT GATE</small><h3>Write</h3><p>Controls new information</p></div><div className="attention-focus-card"><small>FORGET GATE</small><h3>Keep / forget</h3><p>Controls prior memory</p></div><div className="attention-focus-card"><small>OUTPUT GATE</small><h3>Expose</h3><p>Controls hidden state</p></div></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="5000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(5000,Number(e.target.value)||100)))}/></label><label>Learning rate<input type="number" min="0.001" max="0.5" step="0.01" value={learningRate} onChange={e=>setLearningRate(Math.max(0.001,Math.min(0.5,Number(e.target.value)||0.08)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training...":"Train LSTM"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>LSTM training results</h3><span className="pill">{(result.accuracy*100).toFixed(1)}% accuracy</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{result.initial_loss.toFixed(4)}</h3><p>Before training</p></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{result.final_loss.toFixed(4)}</h3><p>After {result.epochs.toLocaleString()} epochs</p></div><div className="attention-focus-card"><small>PARAMETERS</small><h3>{result.learned_parameters.toLocaleString()}</h3><p>Learned weights and biases</p></div></div><h3>Final-step gate activations</h3><div className="attention-weight-list">{Object.entries(result.gate_means).map(([gate,value])=><div className="attention-weight-row" key={gate}><span className="attention-weight-token">{({i:"Input",f:"Forget",o:"Output",g:"Candidate"})[gate]}</span><div className="attention-weight-track"><i style={{width:(value*100)+"%"}}/></div><b>{value.toFixed(3)}</b></div>)}</div><p className="muted">{result.note}</p></div>}<p className="disclaimer">The backend trains this small LSTM from scratch using NumPy and backpropagation through time. The synthetic sequence task is designed for learning, not real-world benchmarking.</p></div>;
}


function GRUTrainingPanel({markLesson}) {
  const [epochs,setEpochs]=useState(3000);
  const [learningRate,setLearningRate]=useState(0.08);
  const [result,setResult]=useState(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const samples=useMemo(()=>{
    const sequences=[],labels=[];
    for(let value=0;value<16;value++){
      sequences.push(Array.from({length:4},(_,step)=>[(value>>step)&1]));
      labels.push(value===0?0:1);
    }
    return {sequences,labels};
  },[]);
  async function train(){
    setBusy(true);setError("");setResult(null);
    try{
      const data=await api("/api/deep-learning/gru",{method:"POST",body:JSON.stringify({
        sequences:samples.sequences,labels:samples.labels,epochs,learning_rate:learningRate,hidden_size:8,seed:42
      })});
      setResult(data);
      await markLesson("deep-learning-gru",true);
    }catch(e){setError(e.message);}
    finally{setBusy(false);}
  }
  return <div className="panel lab-panel"><span className="eyebrow">GATED RECURRENT UNIT · RESET + UPDATE GATES</span><h2>Train a GRU on a binary sequence task</h2><p>The GRU uses a reset gate to control how much past state enters the candidate and an update gate to blend old and candidate states. Train it to detect whether a four-step sequence contains a 1.</p><div className="attention-focus-grid"><div className="attention-focus-card"><small>RESET GATE</small><h3>rₜ</h3><p>Controls past-state contribution</p></div><div className="attention-focus-card"><small>UPDATE GATE</small><h3>zₜ</h3><p>Blends old and candidate state</p></div><div className="attention-focus-card"><small>CANDIDATE</small><h3>nₜ</h3><p>Proposes new state content</p></div></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="5000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(5000,Number(e.target.value)||100)))}/></label><label>Learning rate<input type="number" min="0.001" max="0.5" step="0.01" value={learningRate} onChange={e=>setLearningRate(Math.max(0.001,Math.min(0.5,Number(e.target.value)||0.08)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training...":"Train GRU"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>GRU training results</h3><span className="pill">{(result.accuracy*100).toFixed(1)}% accuracy</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{result.initial_loss.toFixed(4)}</h3><p>Before training</p></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{result.final_loss.toFixed(4)}</h3><p>After {result.epochs.toLocaleString()} epochs</p></div><div className="attention-focus-card"><small>PARAMETERS</small><h3>{result.learned_parameters.toLocaleString()}</h3><p>Learned weights and biases</p></div></div><h3>Final-step gate activations</h3><div className="attention-weight-list">{Object.entries(result.gate_means).map(([gate,value])=><div className="attention-weight-row" key={gate}><span className="attention-weight-token">{gate==="z"?"Update gate":"Reset gate"}</span><div className="attention-weight-track"><i style={{width:(value*100)+"%"}}/></div><b>{value.toFixed(3)}</b></div>)}</div><p className="muted">{result.note}</p></div>}<p className="disclaimer">The backend trains this small GRU from scratch with NumPy and backpropagation through time. This synthetic task is for understanding gated recurrence, not benchmarking real sequence applications.</p></div>;
}

function AutoencoderTrainingPanel({markLesson}) {
  const [epochs, setEpochs] = useState(5000);
  const [learningRate, setLearningRate] = useState(1);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const samples = useMemo(() => ({samples:[
    [0,0,0,0],[0,1,0,1],[1,0,1,0],[1,1,1,1],
    [0,0,0,0],[0,1,0,1],[1,0,1,0],[1,1,1,1],
    [0,0,0,0],[0,1,0,1],[1,0,1,0],[1,1,1,1]
  ]}),[]);
  async function train() {
    setBusy(true); setError(""); setResult(null);
    try {
      const data = await api("/api/deep-learning/autoencoder", {method:"POST", body:JSON.stringify({
        samples:samples.samples, epochs, learning_rate:learningRate, latent_size:2, seed:42
      })});
      setResult(data);
      await markLesson("deep-learning-autoencoder", true);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <div className="panel lab-panel"><span className="eyebrow">UNSUPERVISED REPRESENTATION LEARNING</span><h2>Compress and reconstruct patterns</h2><p>Train a small autoencoder to compress four input features into two latent values, then reconstruct the original input. The synthetic dataset contains four correlated patterns.</p><div className="attention-focus-grid"><div className="attention-focus-card"><small>ENCODER</small><h3>4 → 2</h3><p>Compact latent code</p></div><div className="attention-focus-card"><small>DECODER</small><h3>2 → 4</h3><p>Reconstruction</p></div><div className="attention-focus-card"><small>OBJECTIVE</small><h3>MSE</h3><p>Reconstruction error</p></div></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="5000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(5000,Number(e.target.value)||100)))}/></label><label>Learning rate<input type="number" min="0.001" max="2" step="0.1" value={learningRate} onChange={e=>setLearningRate(Math.max(0.001,Math.min(2,Number(e.target.value)||1)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training...":"Train autoencoder"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>Reconstruction results</h3><span className="pill">{result.epochs.toLocaleString()} epochs</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL MSE</small><h3>{result.initial_mse.toFixed(5)}</h3></div><div className="attention-focus-card"><small>FINAL MSE</small><h3>{result.final_mse.toFixed(5)}</h3></div><div className="attention-focus-card"><small>LATENT SIZE</small><h3>{result.latent_size}</h3></div></div><p>{result.architecture}</p><h3>Original samples</h3><pre className="rag-context">{JSON.stringify(result.original_samples.slice(0,4),null,2)}</pre><h3>Reconstructed samples</h3><pre className="rag-context">{JSON.stringify(result.reconstructions.slice(0,4),null,2)}</pre><h3>Latent vectors</h3><pre className="rag-context">{JSON.stringify(result.latent_vectors.slice(0,4),null,2)}</pre><p className="muted">{result.note}</p></div>}<p className="disclaimer">A tiny undercomplete autoencoder trained from scratch on synthetic four-feature data. It demonstrates encoding, bottleneck compression, decoding and reconstruction loss; it is not a pretrained representation model.</p></div>;
}

function RNNTrainingPanel({markLesson}) {
  const [epochs, setEpochs] = useState(4000);
  const [learningRate, setLearningRate] = useState(0.1);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const samples = useMemo(() => {
    const sequences = [], labels = [];
    for (let value = 0; value < 16; value++) {
      sequences.push(Array.from({length:4}, (_, step) => [(value >> step) & 1]));
      labels.push(value === 0 ? 0 : 1);
    }
    return {sequences, labels};
  }, []);
  async function train() {
    setBusy(true); setError(""); setResult(null);
    try {
      const data = await api("/api/deep-learning/rnn", {method:"POST", body:JSON.stringify({
        sequences:samples.sequences, labels:samples.labels, epochs, learning_rate:learningRate, hidden_size:8, seed:42
      })});
      setResult(data);
      await markLesson("deep-learning-rnn", true);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <div className="panel lab-panel"><span className="eyebrow">RECURRENT NEURAL NETWORK · BPTT</span><h2>Does the sequence contain a signal?</h2><p>Train a vanilla RNN to classify sixteen binary sequences. The target is 1 when any time step contains a 1, otherwise 0. The recurrent weights are shared across time and gradients flow backward through the sequence.</p><div className="attention-focus-grid"><div className="attention-focus-card"><small>INPUT</small><h3>4 time steps</h3><p>Binary sequence</p></div><div className="attention-focus-card"><small>HIDDEN STATE</small><h3>8 units</h3><p>Shared tanh cell</p></div><div className="attention-focus-card"><small>OUTPUT</small><h3>0 / 1</h3><p>Sigmoid classifier</p></div></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="5000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(5000,Number(e.target.value)||100)))}/></label><label>Learning rate<input type="number" min="0.001" max="0.5" step="0.01" value={learningRate} onChange={e=>setLearningRate(Math.max(0.001,Math.min(0.5,Number(e.target.value)||0.1)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training...":"Train vanilla RNN"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>RNN training results</h3><span className="pill">{result.epochs.toLocaleString()} epochs</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{result.initial_loss.toFixed(5)}</h3></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{result.final_loss.toFixed(5)}</h3></div><div className="attention-focus-card"><small>ACCURACY</small><h3>{(result.accuracy*100).toFixed(1)}%</h3></div></div><p>{result.architecture}</p><p className="muted">Predictions: {result.predictions.join(", ")} · targets: {result.labels.join(", ")}</p><p className="muted">{result.note}</p></div>}<p className="disclaimer">This is a vanilla RNN trained from scratch using backpropagation through time. It is not an LSTM or GRU. The task is intentionally small and synthetic for learning.</p></div>;
}

function CNNTrainingPanel({markLesson}) {
  const [epochs, setEpochs] = useState(1200);
  const [learningRate, setLearningRate] = useState(0.08);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const samples = useMemo(() => {
    const images = [], labels = [];
    for (let i = 0; i < 8; i++) {
      const horizontal = Array.from({length:4}, () => [0,0,0,0]);
      horizontal[1 + i % 2] = [1,1,1,1];
      images.push(horizontal); labels.push(0);
    }
    for (let i = 0; i < 8; i++) {
      const vertical = Array.from({length:4}, () => [0,0,0,0]);
      for (let row = 0; row < 4; row++) vertical[row][1 + i % 2] = 1;
      images.push(vertical); labels.push(1);
    }
    return {images, labels};
  }, []);
  async function train() {
    setBusy(true); setError(""); setResult(null);
    try {
      const data = await api("/api/deep-learning/cnn", {method:"POST", body:JSON.stringify({
        images:samples.images, labels:samples.labels, epochs, learning_rate:learningRate, seed:42
      })});
      setResult(data);
      await markLesson("deep-learning-cnn", true);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <div className="panel lab-panel"><span className="eyebrow">NUMERICAL CNN TRAINING</span><h2>Learn horizontal vs vertical image patterns</h2><p>Train a tiny convolutional neural network from scratch on sixteen generated 4×4 images. Four learned 2×2 filters detect local patterns; ReLU and a dense softmax layer classify each image.</p><div className="attention-focus-grid"><div className="attention-focus-card"><small>CLASS 0</small><h3>Horizontal</h3><p>Bright horizontal line</p></div><div className="attention-focus-card"><small>CLASS 1</small><h3>Vertical</h3><p>Bright vertical line</p></div></div><div className="deep-controls"><label>Training epochs<input type="number" min="100" max="3000" step="100" value={epochs} onChange={e=>setEpochs(Math.max(100,Math.min(3000,Number(e.target.value)||100)))}/></label><label>Learning rate<input type="number" min="0.001" max="0.5" step="0.01" value={learningRate} onChange={e=>setLearningRate(Math.max(0.001,Math.min(0.5,Number(e.target.value)||0.08)))}/></label><button className="primary" disabled={busy} onClick={train}>{busy?"Training...":"Train tiny CNN"} <Play size={14}/></button></div>{error&&<div className="error-banner" role="alert">{error}</div>}{result&&<div className="result-card"><div className="result-head"><h3>CNN training results</h3><span className="pill">{result.epochs.toLocaleString()} epochs</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{result.initial_loss.toFixed(5)}</h3></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{result.final_loss.toFixed(5)}</h3></div><div className="attention-focus-card"><small>ACCURACY</small><h3>{(result.accuracy*100).toFixed(1)}%</h3></div></div><p>{result.architecture}</p><p className="muted">Predictions: {result.predictions.join(", ")} · targets: {result.labels.join(", ")}</p><h3>Learned convolution filters</h3><pre className="rag-context">{JSON.stringify(result.filters,null,2)}</pre><p className="muted">{result.note}</p></div>}<p className="disclaimer">This is a tiny, fully trained teaching CNN, not a pretrained image-recognition model. It uses synthetic 4×4 data and NumPy only.</p></div>;
}

function XorTrainingResult({data}) {
  const points=data.loss_history, maxLoss=Math.max(...points.map(p=>p.loss),data.initial_loss), minLoss=Math.min(...points.map(p=>p.loss),data.final_loss), px=i=>30+i/(points.length-1||1)*520, py=v=>190-(v-minLoss)/(maxLoss-minLoss||1)*155;
  const path=points.map((p,i)=>(i?"L":"M")+px(i)+","+py(p.loss)).join(" ");
  return <div className="result-card"><div className="result-head"><h3>Training results</h3><span className="pill">{data.epochs.toLocaleString()} epochs</span></div><div className="attention-focus-grid"><div className="attention-focus-card"><small>INITIAL LOSS</small><h3>{data.initial_loss.toFixed(5)}</h3><p>Before training</p></div><div className="attention-focus-card"><small>FINAL LOSS</small><h3>{data.final_loss.toFixed(5)}</h3><p>After backpropagation</p></div><div className="attention-focus-card"><small>ACCURACY</small><h3>{(data.accuracy*100).toFixed(0)}%</h3><p>On four XOR examples</p></div></div><div className="matrix-section"><h3>Loss curve</h3><svg viewBox="0 0 580 220" role="img" aria-label="Training loss decreases over epochs" style={{width:"100%",maxWidth:700,display:"block"}}><line x1="30" y1="190" x2="550" y2="190" stroke="currentColor" opacity=".4"/><line x1="30" y1="20" x2="30" y2="190" stroke="currentColor" opacity=".4"/><path d={path} fill="none" stroke="#35b8e8" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round"/><text x="30" y="211" fill="currentColor" fontSize="10">Start</text><text x="550" y="211" textAnchor="end" fill="currentColor" fontSize="10">Epoch {data.epochs}</text></svg><p className="muted">Mean-squared error over training. Lower loss means predictions are closer to the target labels.</p></div><div className="table-scroll"><table><thead><tr><th>Input x₁</th><th>Input x₂</th><th>Target</th><th>Predicted probability</th><th>Class</th></tr></thead><tbody>{data.samples.map((row,i)=><tr key={i}><td>{row.inputs[0]}</td><td>{row.inputs[1]}</td><td>{row.target}</td><td>{row.probability.toFixed(4)}</td><td>{row.prediction}</td></tr>)}</tbody></table></div><div className="foundation-takeaway"><b>What the hidden layer learned</b><p>Each row below shows the four hidden-neuron activations for one XOR input. The network combines these intermediate features to produce its final output.</p><div className="table-scroll"><table><thead><tr><th>Input</th>{[1,2,3,4].map(n=><th key={n}>Neuron {n}</th>)}</tr></thead><tbody>{data.hidden_activations.map((row,i)=><tr key={i}><th>{data.samples[i].inputs.join(", ")}</th>{row.map((v,j)=><td key={j}>{v.toFixed(3)}</td>)}</tr>)}</tbody></table></div></div><p className="muted">{data.note}</p></div>;
}

function RegressionResult({data}) {
  const xs=data.x, ys=data.y, minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys,...data.predictions), maxY=Math.max(...ys,...data.predictions);
  const px=x=>30+(x-minX)/(maxX-minX||1)*440;
  const py=y=>220-(y-minY)/(maxY-minY||1)*190;
  const line=[{x:minX,y:data.slope*minX+data.intercept},{x:maxX,y:data.slope*maxX+data.intercept}];
  return <div className="result-card"><span className="eyebrow">FITTED MODEL</span><h3>ŷ = {data.slope.toFixed(4)}x {data.intercept<0?"−":"+"} {Math.abs(data.intercept).toFixed(4)}</h3><div className="attention-focus-grid"><div className="attention-focus-card"><small>MAE</small><h3>{data.metrics.mae.toFixed(4)}</h3><p>Mean absolute error</p></div><div className="attention-focus-card"><small>MSE</small><h3>{data.metrics.mse.toFixed(4)}</h3><p>Mean squared error</p></div><div className="attention-focus-card"><small>R²</small><h3>{data.metrics.r2.toFixed(4)}</h3><p>Coefficient of determination</p></div></div><div className="matrix-section"><h3>Data and fitted line</h3><svg viewBox="0 0 500 250" role="img" aria-label="Scatter plot of data points and fitted linear regression line" style={{width:"100%",maxWidth:650,display:"block"}}><line x1="30" y1="220" x2="470" y2="220" stroke="currentColor" opacity=".4"/><line x1="30" y1="20" x2="30" y2="220" stroke="currentColor" opacity=".4"/><line x1={px(line[0].x)} y1={py(line[0].y)} x2={px(line[1].x)} y2={py(line[1].y)} stroke="#7c5ce6" strokeWidth="3"/>{xs.map((x,i)=><circle key={i} cx={px(x)} cy={py(ys[i])} r="6" fill="#28a9dc" stroke="white" strokeWidth="1.5"/> )}</svg><p className="muted">Blue dots: observed data · Violet line: least-squares prediction</p></div><div className="table-scroll"><table><thead><tr><th>x</th><th>Actual y</th><th>Predicted ŷ</th><th>Residual</th></tr></thead><tbody>{xs.map((x,i)=><tr key={i}><td>{x}</td><td>{ys[i]}</td><td>{data.predictions[i].toFixed(4)}</td><td>{(ys[i]-data.predictions[i]).toFixed(4)}</td></tr>)}</tbody></table></div><p className="muted">{data.explanation}</p></div>;
}

function Home({progressPercent,geminiReady,navigate,completed}) {
  return <><section className="hero"><div className="hero-copy"><span className="eyebrow"><Sparkles size={13}/> YOUR AI / ML CLASSROOM</span><h1>Understand the<br/>technology behind <em>GPT.</em></h1><p>Learn the foundations, inspect Transformer internals, calculate attention and ask an AI tutor to explain difficult concepts.</p><button className="primary" onClick={()=>navigate("Transformer Lab")}>Explore Transformer Lab <ChevronRight size={16}/></button></div><div className="hero-graphic"><div className="hero-orbit"/><div className="hero-core"><BrainCircuit size={58}/></div><span className="float-tag tag-a">TOKENS</span><span className="float-tag tag-b">ATTENTION</span><span className="float-tag tag-c">GPT</span></div></section><div className="dashboard-row"><div className="panel progress-widget"><span className="eyebrow">YOUR LEARNING</span><h2>{progressPercent}% completed</h2><div className="progress-track"><i style={{width:progressPercent+"%"}}/></div><p>{completed} tracked lessons completed</p><button className="text-button" onClick={()=>navigate("Learning Progress")}>View progress →</button></div><div className="panel tutor-widget"><span className="eyebrow">AI TUTOR</span><h2>{geminiReady?"Ready to teach":"Setup required"}</h2><p>{geminiReady?"Ask questions and explore concepts with your configured Gemini tutor.":"Configure GEMINI_API_KEY in the backend .env file to enable live tutoring."}</p><button className="text-button" onClick={()=>navigate("AI Tutor")}>Open AI Tutor →</button></div></div><div className="section-title"><div><span className="eyebrow">START EXPLORING</span><h2>Learning laboratories</h2></div></div><div className="home-grid"><HomeCard icon={Network} title="Transformer Lab" desc="Explore the 14-stage processing pipeline." onClick={()=>navigate("Transformer Lab")}/><HomeCard icon={Calculator} title="Mathematics Lab" desc="Calculate softmax, dot products and matrix operations." onClick={()=>navigate("Mathematics Lab")}/><HomeCard icon={ScanText} title="Tokenizer Lab" desc="Convert your text into tokens and token IDs." onClick={()=>navigate("Tokenizer Lab")}/><HomeCard icon={Activity} title="Attention Visualizer" desc="Inspect Q, K, V, scores, weights and outputs." onClick={()=>navigate("Attention Visualizer")}/><HomeCard icon={GraduationCap} title="Quizzes" desc="Test your understanding with evaluated questions." onClick={()=>navigate("Quizzes and Assessments")}/><HomeCard icon={MessageSquare} title="AI Tutor" desc="Ask a question and get a contextual explanation." onClick={()=>navigate("AI Tutor")}/></div></>;
}
function HomeCard({icon:Icon,title,desc,onClick}){return <button className="home-card" onClick={onClick}><span className="home-icon"><Icon size={20}/></span><h3>{title}</h3><p>{desc}</p><span className="card-link">Open module ↗</span></button>}
function PageHeading({eyebrow,title,desc}){return <div className="page-heading"><div><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{desc}</p></div></div>}
function BPEResult({data}) {
  return <div className="result-card bpe-result"><div className="stats-grid"><div><b>{data.original_byte_count}</b><span>UTF-8 bytes</span></div><div><b>{data.token_count}</b><span>Final tokens</span></div><div><b>{data.merge_count}</b><span>Learned merges</span></div><div><b>{data.compression_ratio}×</b><span>Bytes / token</span></div></div><div className="result-head"><h3>Final BPE tokens</h3><span className="pill">{data.vocabulary_size} vocabulary entries</span></div><div className="bpe-token-list">{data.tokens.map(token=><article className="bpe-token" key={token.position}><small>#{token.position} · ID {token.token_id}</small><b>{token.token}</b><code>{token.bytes_hex}</code></article>)}</div><div className="matrix-section"><h3>Merge history</h3><div className="bpe-merge-list">{data.merges.slice(0,40).map(merge=><div key={merge.merge_number}><span>{merge.merge_number}.</span><code>{merge.left_id} + {merge.right_id} → {merge.new_token_id}</code><small>count {merge.frequency}</small><b>{merge.token_preview}</b></div>)}</div></div><div className="foundation-takeaway"><b>Round-trip check: {data.round_trip_exact ? "PASS" : "FAILED"}</b><p>Decoded text: {data.decoded_text}</p></div><p className="muted">{data.note}</p></div>;
}

function TokenOutput({data}){return <div className="result-section"><div className="result-head"><h3>Token output</h3><span className="pill">{data.token_count} tokens</span></div><div className="token-row">{data.tokens.map((t,i)=><span className="token-chip" key={i}><small>{data.token_ids[i]}</small>{t}</span>)}</div><h3>Vocabulary map</h3><pre>{JSON.stringify(data.vocabulary,null,2)}</pre><p className="disclaimer">{data.note}</p></div>}
function Matrix({title,tokens,values,rowLabels=tokens}){return <div className="matrix-section"><h3>{title}</h3><div className="table-scroll"><table><thead><tr><th>Row / Col</th>{tokens.map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>{values.map((row,i)=><tr key={i}><th>{rowLabels[i]??i}</th>{row.map((v,j)=><td key={j} style={{background:"rgba(48,174,231,"+Math.max(.06,Math.min(.8,Math.abs(v)))+")"}}>{v<=-1e8?"−∞":Number(v).toFixed(3)}</td>)}</tr>)}</tbody></table></div></div>}
function Architecture({title,kind,desc,flow}){return <article className="architecture-card"><span className="pill">{kind}</span><h2>{title}</h2><p>{desc}</p><div className="flow-text">{flow}</div></article>}
function ComingSoon({title,reason}){return <section><PageHeading eyebrow="ROADMAP MODULE" title={title} desc="This module is not yet implemented."/><div className="panel coming-panel"><span className="pill warning">NOT IMPLEMENTED</span><h2>Coming in a later phase</h2><p>{reason}</p><p className="disclaimer">No placeholder controls are shown as functional.</p></div></section>}

export default App;
