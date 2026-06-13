import { useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowDownToLine,
  Brain,
  CheckCircle2,
  FileDown,
  FileText,
  Gauge,
  Loader2,
  Search,
  Sparkles,
  UploadCloud,
} from "lucide-react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const sampleJobDescription = `We are looking for a React.js and Python developer with experience building AI/ML applications. The ideal candidate has worked with FastAPI, REST APIs, NLP, semantic search, embeddings, generative AI, data analysis, and resume/job matching workflows. Experience with frontend dashboards, PDF parsing, keyword extraction, and model evaluation is preferred.`;

function App() {
  const [resumeFile, setResumeFile] = useState(null);
  const [jobDescription, setJobDescription] = useState(sampleJobDescription);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const sortedSections = useMemo(() => {
    if (!result?.section_scores) return [];
    return Object.entries(result.section_scores).sort((a, b) => b[1].score - a[1].score);
  }, [result]);

  async function handleAnalyze(event) {
    event.preventDefault();
    setError("");

    if (!resumeFile) {
      setError("Upload a PDF, DOCX, or TXT resume first.");
      return;
    }

    if (jobDescription.trim().split(/\s+/).length < 20) {
      setError("Paste a fuller job description so the analyzer has enough signal.");
      return;
    }

    const formData = new FormData();
    formData.append("resume", resumeFile);
    formData.append("job_description", jobDescription);

    setIsLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Unable to analyze resume.");
      }

      setResult(payload);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsLoading(false);
    }
  }

  function downloadSuggestions() {
    if (!result?.downloadable_suggestions) return;

    const blob = new Blob([result.downloadable_suggestions], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "resume-improvement-suggestions.md";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function downloadPdfReport() {
    if (!result) return;

    const pdfContent = buildPdfReport(result);
    const blob = new Blob([pdfContent], { type: "application/pdf" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "resume-analysis-report.pdf";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  return (
    <main className="app-shell">
      <section className="workspace">
        <aside className="input-panel">
          <div className="brand-row">
            <div className="brand-mark">
              <Brain size={24} aria-hidden="true" />
            </div>
            <div>
              <h1>AI Resume Analyzer</h1>
              <p>ATS-focused resume scoring for AI/ML and frontend roles.</p>
            </div>
          </div>

          <form onSubmit={handleAnalyze} className="analyzer-form">
            <label className="upload-zone">
              <UploadCloud size={28} aria-hidden="true" />
              <span>{resumeFile ? resumeFile.name : "Upload PDF, DOCX, or TXT resume"}</span>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={(event) => setResumeFile(event.target.files?.[0] || null)}
              />
            </label>

            <label className="field-label" htmlFor="job-description">
              Target job description
            </label>
            <textarea
              id="job-description"
              value={jobDescription}
              onChange={(event) => setJobDescription(event.target.value)}
              rows={13}
              placeholder="Paste the job description here..."
            />

            {error ? (
              <div className="error-banner">
                <AlertCircle size={18} aria-hidden="true" />
                <span>{error}</span>
              </div>
            ) : null}

            <button type="submit" className="primary-action" disabled={isLoading}>
              {isLoading ? <Loader2 className="spin" size={18} /> : <Search size={18} />}
              <span>{isLoading ? "Analyzing resume" : "Analyze resume"}</span>
            </button>
          </form>
        </aside>

        <section className="dashboard">
          {!result ? <EmptyState /> : null}
          {result ? (
            <>
              <div className="score-grid">
                <ScoreCard
                  title="ATS match"
                  score={result.overall_score}
                  icon={<Gauge size={20} />}
                  tone="strong"
                />
                <ScoreCard title="Semantic" score={result.semantic_score} icon={<Brain size={20} />} />
                <ScoreCard title="Keywords" score={result.keyword_score} icon={<CheckCircle2 size={20} />} />
                <ScoreCard title="Sections" score={result.section_score} icon={<FileText size={20} />} />
              </div>

              <div className="dashboard-grid">
                <section className="panel wide">
                  <div className="panel-header">
                    <div>
                      <h2>Section-wise scoring</h2>
                      <p>Skills, Experience, Projects, and Education weighted for ATS fit.</p>
                    </div>
                  </div>
                  <div className="section-list">
                    {sortedSections.map(([section, payload]) => (
                      <SectionScore key={section} section={section} payload={payload} />
                    ))}
                  </div>
                </section>

                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <h2>Missing keywords</h2>
                      <p>Recommendations pulled from the job description.</p>
                    </div>
                  </div>
                  <KeywordCloud keywords={result.missing_keywords} emptyText="No major missing keywords found." />
                </section>

                <section className="panel">
                  <div className="panel-header">
                    <div>
                      <h2>Matched keywords</h2>
                      <p>Terms already detected in the resume.</p>
                    </div>
                  </div>
                  <KeywordCloud keywords={result.matched_keywords} emptyText="No strong keyword matches found." />
                </section>

                <section className="panel wide">
                  <div className="panel-header actions-header">
                    <div>
                      <h2>Improvement suggestions</h2>
                      <p>Downloadable guidance for improving the next resume version.</p>
                    </div>
                    <div className="download-actions">
                      <button type="button" className="download-action" onClick={downloadSuggestions} title="Download Markdown">
                        <ArrowDownToLine size={17} aria-hidden="true" />
                        <span>MD</span>
                      </button>
                      <button type="button" className="download-action" onClick={downloadPdfReport} title="Download PDF">
                        <FileDown size={17} aria-hidden="true" />
                        <span>PDF</span>
                      </button>
                    </div>
                  </div>
                  <ol className="suggestion-list">
                    {result.recommendations.map((recommendation) => (
                      <li key={recommendation}>{recommendation}</li>
                    ))}
                  </ol>
                </section>
              </div>
            </>
          ) : null}
        </section>
      </section>
    </main>
  );
}

function EmptyState() {
  return (
    <div className="empty-state">
      <Sparkles size={30} aria-hidden="true" />
      <h2>Upload a resume to see the ATS dashboard</h2>
      <p>
        The analyzer returns semantic similarity, keyword coverage, section scores,
        missing keywords, and downloadable improvement notes.
      </p>
    </div>
  );
}

function ScoreCard({ title, score, icon, tone = "" }) {
  return (
    <article className={`score-card ${tone}`}>
      <div className="score-card-header">
        <span>{icon}</span>
        <h2>{title}</h2>
      </div>
      <div className="score-value">{score}</div>
      <div className="meter" aria-hidden="true">
        <span style={{ width: `${score}%` }} />
      </div>
    </article>
  );
}

function SectionScore({ section, payload }) {
  return (
    <article className="section-score">
      <div className="section-score-top">
        <div>
          <h3>{section}</h3>
          <p>
            Semantic {payload.semantic_score}% | Keywords {payload.keyword_coverage}%
          </p>
        </div>
        <strong>{payload.score}</strong>
      </div>
      <div className="meter compact" aria-hidden="true">
        <span style={{ width: `${payload.score}%` }} />
      </div>
      {!payload.present ? <span className="missing-section">Section not clearly detected</span> : null}
    </article>
  );
}

function KeywordCloud({ keywords, emptyText }) {
  if (!keywords?.length) {
    return <p className="muted">{emptyText}</p>;
  }

  return (
    <div className="keyword-cloud">
      {keywords.slice(0, 22).map((keyword) => (
        <span key={keyword}>{keyword}</span>
      ))}
    </div>
  );
}

function buildPdfReport(result) {
  const lines = [
    "AI Resume Analyzer Report",
    "",
    `Overall ATS Score: ${result.overall_score}/100`,
    `Semantic Match Score: ${result.semantic_score}/100`,
    `Keyword Match Score: ${result.keyword_score}/100`,
    `Section Score: ${result.section_score}/100`,
    "",
    "Section Scores",
    ...Object.entries(result.section_scores || {}).map(
      ([section, payload]) =>
        `${titleCase(section)}: ${payload.score}/100 | Semantic ${payload.semantic_score}% | Keywords ${payload.keyword_coverage}%`
    ),
    "",
    "Matched Keywords",
    formatKeywordLine(result.matched_keywords),
    "",
    "Missing Keywords",
    formatKeywordLine(result.missing_keywords),
    "",
    "Improvement Suggestions",
    ...result.recommendations.map((recommendation, index) => `${index + 1}. ${recommendation}`),
  ];

  return createSimplePdf(lines);
}

function formatKeywordLine(keywords) {
  return keywords?.length ? keywords.join(", ") : "None found.";
}

function titleCase(value) {
  return value.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function createSimplePdf(lines) {
  const pageWidth = 595;
  const pageHeight = 842;
  const marginX = 54;
  const marginTop = 60;
  const lineHeight = 16;
  const maxChars = 88;
  const pages = paginateLines(lines.flatMap((line) => wrapPdfLine(line, maxChars)), {
    pageHeight,
    marginTop,
    lineHeight,
  });

  const objects = [];
  const catalogId = addObject(objects, "<< /Type /Catalog /Pages 2 0 R >>");
  const pagesId = addObject(objects, "__PAGES__");
  const fontId = addObject(objects, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
  const pageIds = [];

  pages.forEach((pageLines) => {
    const content = buildPageContent(pageLines, { marginX, marginTop, pageHeight, lineHeight });
    const contentId = addObject(
      objects,
      `<< /Length ${byteLength(content)} >>\nstream\n${content}\nendstream`
    );
    const pageId = addObject(
      objects,
      `<< /Type /Page /Parent ${pagesId} 0 R /MediaBox [0 0 ${pageWidth} ${pageHeight}] /Resources << /Font << /F1 ${fontId} 0 R >> >> /Contents ${contentId} 0 R >>`
    );
    pageIds.push(pageId);
  });

  objects[pagesId - 1] = {
    id: pagesId,
    body: `<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] /Count ${pageIds.length} >>`,
  };

  return assemblePdf(objects, catalogId);
}

function addObject(objects, body) {
  const id = objects.length + 1;
  objects.push({ id, body });
  return id;
}

function paginateLines(lines, { pageHeight, marginTop, lineHeight }) {
  const usableLines = Math.floor((pageHeight - marginTop * 2) / lineHeight);
  const pages = [];
  for (let index = 0; index < lines.length; index += usableLines) {
    pages.push(lines.slice(index, index + usableLines));
  }
  return pages.length ? pages : [["AI Resume Analyzer Report"]];
}

function wrapPdfLine(line, maxChars) {
  const cleanedLine = sanitizePdfText(line);
  if (!cleanedLine) return [""];

  const words = cleanedLine.split(/\s+/);
  const wrapped = [];
  let current = "";

  words.forEach((word) => {
    const next = current ? `${current} ${word}` : word;
    if (next.length > maxChars && current) {
      wrapped.push(current);
      current = word;
    } else {
      current = next;
    }
  });

  if (current) wrapped.push(current);
  return wrapped;
}

function buildPageContent(lines, { marginX, marginTop, pageHeight, lineHeight }) {
  const commands = ["BT", "/F1 11 Tf", "14 TL"];
  lines.forEach((line, index) => {
    const y = pageHeight - marginTop - index * lineHeight;
    const fontSize = index === 0 && line === "AI Resume Analyzer Report" ? 16 : 11;
    commands.push(`/F1 ${fontSize} Tf`);
    commands.push(`${marginX} ${y} Td`);
    commands.push(`(${escapePdfText(line)}) Tj`);
    commands.push(`${-marginX} ${-y} Td`);
  });
  commands.push("ET");
  return commands.join("\n");
}

function assemblePdf(objects, catalogId) {
  let pdf = "%PDF-1.4\n";
  const offsets = [0];

  objects.forEach((object) => {
    offsets.push(byteLength(pdf));
    pdf += `${object.id} 0 obj\n${object.body}\nendobj\n`;
  });

  const xrefOffset = byteLength(pdf);
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += "0000000000 65535 f \n";
  offsets.slice(1).forEach((offset) => {
    pdf += `${String(offset).padStart(10, "0")} 00000 n \n`;
  });
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root ${catalogId} 0 R >>\n`;
  pdf += `startxref\n${xrefOffset}\n%%EOF`;

  return new Uint8Array([...pdf].map((character) => character.charCodeAt(0)));
}

function sanitizePdfText(value) {
  return String(value)
    .replace(/[^\x20-\x7E]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function escapePdfText(value) {
  return sanitizePdfText(value).replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
}

function byteLength(value) {
  return new Blob([value]).size;
}

export default App;
