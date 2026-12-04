import type { ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remend from "remend";

//: While a turn streams, an unfinished "**" or an open code fence would flash as
//: literal text. remend closes those markers; incomplete links fall back to their
//: label so no placeholder URL ever appears.
const STREAMING_OPTIONS = {
  linkMode: "text-only" as const,
  images: false,
  katex: false,
  inlineKatex: false,
};

/**
 * Renders assistant answers as Markdown.
 *
 * HTML is not enabled: react-markdown drops raw HTML unless `rehype-raw` is
 * added, which keeps model output from injecting markup. Links are forced to
 * open in a new tab, and every block element maps to a plain semantic tag so the
 * shared stylesheet can theme it with Material Design tokens.
 */
export function Markdown({
  children,
  streaming = false,
}: {
  children: string;
  streaming?: boolean;
}) {
  const source = streaming ? remend(children, STREAMING_OPTIONS) : children;
  return (
    <div className="assistant-markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a({ href, children: label }) {
            return (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {label}
              </a>
            );
          },
          table({ children: body }) {
            return (
              <div className="assistant-table-scroll">
                <table>{body}</table>
              </div>
            );
          },
          pre({ children: body }) {
            return (
              <pre className="assistant-code-block">
                {body}
              </pre>
            );
          },
          code({ className, children: body }) {
            const text = String(body ?? "");
            const isBlock = Boolean(className) || text.includes("\n");
            if (isBlock) {
              return <code className={className}>{text.replace(/\n$/, "")}</code>;
            }
            return <code className="assistant-inline-code">{text}</code>;
          },
          h1({ children: body }) {
            return <h4>{body}</h4>;
          },
          h2({ children: body }) {
            return <h4>{body}</h4>;
          },
          h3({ children: body }) {
            return <h5>{body}</h5>;
          },
          h4({ children: body }) {
            return <h5>{body}</h5>;
          },
          h5({ children: body }) {
            return <h6>{body}</h6>;
          },
          h6({ children: body }) {
            return <h6>{body}</h6>;
          },
          p({ children: body }) {
            return <p>{body}</p>;
          },
          ul({ children: body }) {
            return <ul>{body}</ul>;
          },
          ol({ children: body }) {
            return <ol>{body}</ol>;
          },
          blockquote({ children: body }) {
            return <blockquote>{body}</blockquote>;
          },
          hr() {
            return <hr />;
          },
        }}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}

export function MarkdownText({ text }: { text: string }): ReactNode {
  return <Markdown>{text}</Markdown>;
}
