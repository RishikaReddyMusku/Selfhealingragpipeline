
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileSearch,
  FileUp,
  Loader2,
  RefreshCcw,
  Send,
  ShieldCheck,
  X,
} from "lucide-react";

import { useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";

import { AskResponse, askQuestion } from "./api";

const defaultQuestion = "What makes this RAG pipeline self-healing?";

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [question, setQuestion] = useState(defaultQuestion);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [status, setStatus] = useState<string>("Ready");
  const [error, setError] = useState<string | null>(null);
  const [isIngesting, setIsIngesting] = useState(false);
  const [isAsking, setIsAsking] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const approved = result?.critique?.approved ?? false;
  const sourceCount = result?.sources.length ?? 0;
  const traceCount = result?.trace.length ?? 0;
  const runTimeMs = Math.round(result?.metrics.total_elapsed_ms ?? 0);
  const retrievalRetries = result?.metrics.retrieval_attempts ?? 0;
  const generationRetries = result?.metrics.generation_attempts ?? 0;

  const verdictLabel = useMemo(() => {
    if (!result?.critique) {
      return "No verdict yet";
    }

    return result.critique.approved ? "Approved" : "Rejected";
  }, [result]);

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!selectedFile) {
      setError("Please select a document first.");
      return;
    }

    setError(null);
    setIsIngesting(true);
    setStatus("Uploading and indexing document");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch("/upload", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setStatus(
        `Indexed ${data.chunks_indexed} chunks from ${data.filename}`
      );

      setSelectedFile(null);

      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Document upload failed."
      );
      setStatus("Upload failed");
    } finally {
      setIsIngesting(false);
    }
  }

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!question.trim()) {
      setError("Please enter a question.");
      return;
    }

    setError(null);
    setIsAsking(true);
    setStatus("Running self-healing graph");

    try {
      const response = await askQuestion(question);

      setResult(response);

      setStatus(
        response.critique?.approved
          ? "Answer approved"
          : "Fallback returned"
      );
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Question failed"
      );
      setStatus("Request failed");
    } finally {
      setIsAsking(false);
    }
  }

  return (
    <main className="app-shell">
      <section className="topbar" aria-label="Project summary">
        <div>
          <p className="eyebrow">LangGraph RAG Control Surface</p>
          <h1>Self-Healing RAG Pipeline</h1>
        </div>

        <div className="status-pill" title="Current system status">
          {isIngesting || isAsking ? (
            <Loader2 className="spin" size={18} />
          ) : (
            <ShieldCheck size={18} />
          )}

          <span>{status}</span>
        </div>
      </section>

      {error && (
        <section className="alert" role="alert">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </section>
      )}

      <section className="workspace-grid">
        <div className="control-panel">

          {/* DOCUMENT UPLOAD */}

          <form className="tool-form" onSubmit={handleUpload}>
            <div className="field-group">
              <label htmlFor="document-file">
                Upload Your Documents
              </label>

              <div className="upload-area">
                <FileUp size={32} />

                <p>
                  Select a document from your computer
                </p>

                <small>Supported formats: PDF, DOCX, TXT, MD</small>

                <input
                  ref={fileInputRef}
                  id="document-file"
                  type="file"
                  accept=".pdf,.docx,.txt,.md"
                  onChange={(event) =>
                    setSelectedFile(
                      event.target.files?.[0] ?? null
                    )
                  }
                  disabled={isIngesting}
                />

                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isIngesting}
                >
                  <FileSearch size={17} />
                  Browse Files
                </button>
              </div>

              {selectedFile && (
                <div className="selected-file">
                  <Database size={18} />

                  <span>{selectedFile.name}</span>

                  <button
                    type="button"
                    onClick={() => {
                      setSelectedFile(null);

                      if (fileInputRef.current) {
                        fileInputRef.current.value = "";
                      }
                    }}
                    disabled={isIngesting}
                    aria-label="Remove selected file"
                  >
                    <X size={17} />
                  </button>
                </div>
              )}
            </div>

            <button
              className="primary-button"
              type="submit"
              disabled={isIngesting || !selectedFile}
            >
              {isIngesting ? (
                <Loader2 className="spin" size={18} />
              ) : (
                <Database size={18} />
              )}

              <span>
                {isIngesting ? "Uploading..." : "Upload and Index"}
              </span>
            </button>
          </form>

          {/* ASK QUESTION */}

          <form
            className="tool-form question-form"
            onSubmit={handleAsk}
          >
            <div className="field-group">
              <label htmlFor="question">
                Ask a Question
              </label>

              <textarea
                id="question"
                value={question}
                onChange={(event) =>
                  setQuestion(event.target.value)
                }
                rows={6}
              />
            </div>

            <button
              className="primary-button"
              type="submit"
              disabled={isAsking || !question.trim()}
            >
              {isAsking ? (
                <Loader2 className="spin" size={18} />
              ) : (
                <Send size={18} />
              )}

              <span>Ask</span>
            </button>
          </form>
        </div>

        {/* ANSWER PANEL */}

        <div className="answer-panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Grounded Response</p>
              <h2>Answer</h2>
            </div>

            <div className={approved ? "verdict approved" : "verdict"}>
              {approved ? (
                <CheckCircle2 size={18} />
              ) : (
                <RefreshCcw size={18} />
              )}

              <span>{verdictLabel}</span>
            </div>
          </div>

          <div className="answer-body">
            {result ? (
              <p>{result.answer}</p>
            ) : (
              <p className="placeholder">
                Run a question to see the critic-reviewed answer.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* METRICS */}

      <section className="metrics-row" aria-label="Run metrics">
        <Metric
          label="Attempts"
          value={String(result?.attempts ?? 0)}
        />

        <Metric
          label="Run Time (ms)"
          value={String(runTimeMs)}
        />

        <Metric
          label="Sources"
          value={String(sourceCount)}
        />

        <Metric
          label="Trace Events"
          value={String(traceCount)}
        />

        <Metric
          label="Retrieval Retries"
          value={String(retrievalRetries)}
        />

        <Metric
          label="Generation Retries"
          value={String(generationRetries)}
        />
      </section>

      {/* CRITIC AND SOURCES */}

      <section className="details-grid">
        <div className="detail-panel">
          <div className="panel-header compact">
            <div>
              <p className="eyebrow">Critic</p>
              <h2>Verdict</h2>
            </div>

            <ShieldCheck size={20} />
          </div>

          {result?.critique ? (
            <dl className="verdict-list">
              <dt>Reason</dt>
              <dd>{result.critique.reason}</dd>

              <dt>Repair route</dt>
              <dd>{result.critique.retry_type}</dd>

              <dt>Feedback</dt>
              <dd>{result.critique.feedback}</dd>
            </dl>
          ) : (
            <p className="placeholder">
              The critic verdict will appear after the graph runs.
            </p>
          )}
        </div>

        <div className="detail-panel">
          <div className="panel-header compact">
            <div>
              <p className="eyebrow">Retrieval</p>
              <h2>Sources</h2>
            </div>

            <FileSearch size={20} />
          </div>

          {result?.sources.length ? (
            <ul className="source-list">
              {result.sources.map((source) => (
                <li key={source}>{source}</li>
              ))}
            </ul>
          ) : (
            <p className="placeholder">
              Retrieved sources will appear here.
            </p>
          )}
        </div>
      </section>

      {/* WORKFLOW TRACE */}

      <section className="trace-panel">
        <div className="panel-header compact">
          <div>
            <p className="eyebrow">LangGraph</p>
            <h2>Workflow Trace</h2>
          </div>

          <RefreshCcw size={20} />
        </div>

        {result?.trace.length ? (
          <ol className="trace-list">
            {result.trace.map((event, index) => (
              <li key={`${event.step}-${index}`}>
                <span className="trace-step">
                  {event.step}
                </span>

                <span className="trace-status">
                  {event.status}
                </span>

                <p>
                  {event.detail}

                  <br />

                  <small>
                    {event.at ? `at ${event.at}` : "at n/a"} | elapsed{" "}
                    {typeof event.elapsed_ms === "number"
                      ? `${event.elapsed_ms} ms`
                      : "n/a ms"}
                  </small>
                </p>
              </li>
            ))}
          </ol>
        ) : (
          <p className="placeholder">
            Each graph node will log its decision here.
          </p>
        )}
      </section>
    </main>
  );
}

function Metric({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default App;
