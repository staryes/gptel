;;; gptel-mistral.el --- Mistral reasoning support for gptel -*- lexical-binding: t; -*-

;; Adds a `gptel-mistral' backend subtype that knows how to parse the
;; chunk-array `content' shape returned by Mistral reasoning models
;; (mistral-small-latest with reasoning_effort, magistral-*).
;;
;; Mistral returns:
;;   "delta": {"content": [{"type":"thinking","thinking":[{"type":"text","text":"..."}]},
;;                         {"type":"text","text":"..."}]}
;;
;; gptel's OpenAI parser expects `delta.content' to be a string and
;; `delta.reasoning_content' (or `:reasoning') for the thinking trace.
;; This file implements a parser that translates the former into the
;; latter purely in elisp — no subprocess, no proxy.

;;; Code:

(require 'gptel)
(require 'gptel-openai)
(require 'cl-lib)
(require 'map)
(require 'seq)

(cl-defstruct (gptel-mistral
               (:include gptel-openai)
               (:copier nil)
               (:constructor gptel--make-mistral)))

(defun gptel-mistral--flatten-text (node)
  "Pull plain text out of a Mistral nested-text NODE.
NODE can be a string, a vector or list of {:type \"text\" :text ...}
chunks, or a single such chunk."
  (cond
   ((null node) "")
   ((stringp node) node)
   ((and (listp node) (plist-member node :type))   ;single chunk plist
    (or (plist-get node :text) ""))
   ((or (vectorp node) (listp node))
    (let (parts)
      (seq-doseq (item node)
        (cond
         ((stringp item) (push item parts))
         ((and (listp item) (equal (plist-get item :type) "text"))
          (push (or (plist-get item :text) "") parts))))
      (apply #'concat (nreverse parts))))
   (t "")))

(defun gptel-mistral--split-content (content info)
  "Split Mistral CONTENT into visible text; accumulate thinking into INFO.
CONTENT can be a string (plain final answer) or a vector/list of
typed chunks. Returns the visible text contributed by this delta.
Mutates INFO so gptel's stream filter sees the reasoning trace."
  (cond
   ((or (null content) (eq content :null)) "")
   ((stringp content) content)
   ((or (vectorp content) (listp content))
    (let (text-parts reasoning-parts)
      (seq-doseq (chunk content)
        (when (and (listp chunk) (plist-member chunk :type))
          (pcase (plist-get chunk :type)
            ("text"
             (push (or (plist-get chunk :text) "") text-parts))
            ("thinking"
             (push (gptel-mistral--flatten-text
                    (plist-get chunk :thinking))
                   reasoning-parts)))))
      (let ((reasoning (apply #'concat (nreverse reasoning-parts))))
        (when (and reasoning (length> reasoning 0))
          (plist-put info :reasoning
                     (concat (or (plist-get info :reasoning) "")
                             reasoning))
          ;; mirror to :reasoning-chunks so tool-call paths stay consistent
          (plist-put info :reasoning-chunks
                     (cons reasoning
                           (or (plist-get info :reasoning-chunks)
                               (list :reasoning_content))))))
      (apply #'concat (nreverse text-parts))))
   (t "")))

(cl-defmethod gptel-curl--parse-stream ((_backend gptel-mistral) info)
  "Parse a Mistral streaming response from the current buffer."
  (let (content-strs)
    (condition-case nil
        (while (re-search-forward "^data:" nil t)
          (save-match-data
            (unless (looking-at-p " *\\[DONE\\]")
              (when-let* ((response (gptel--json-read))
                          (delta (map-nested-elt
                                  response '(:choices 0 :delta))))
                (let* ((content (plist-get delta :content))
                       (text (gptel-mistral--split-content content info)))
                  (when (and text (length> text 0))
                    (push text content-strs)))
                ;; Some non-reasoning Mistral chunks still carry usage / role only
                ;; — falling through here is fine.
                ))))
      (error nil))
    (apply #'concat (nreverse content-strs))))

(cl-defmethod gptel--parse-response ((_backend gptel-mistral) response info)
  "Parse a Mistral non-streaming RESPONSE; return visible text.
Records reasoning into INFO."
  (let* ((message (map-nested-elt response '(:choices 0 :message)))
         (content (plist-get message :content)))
    (gptel-mistral--split-content content info)))

;;;###autoload
(cl-defun gptel-make-mistral (name &rest args)
  "Register a Mistral backend named NAME.
ARGS are forwarded to `gptel-make-openai' verbatim. Accepts the same
keys (:host, :key, :models, :stream, :endpoint, :protocol,
:request-params, :curl-args, ...).

Behaves identically to a plain OpenAI backend except that streaming and
non-streaming responses are parsed with awareness of Mistral's
chunk-array content format (used by reasoning models)."
  (let ((backend (apply #'gptel-make-openai name args)))
    ;; Re-tag the underlying record so cl-defmethod dispatches to
    ;; gptel-mistral. Records are type-tagged at slot 0; this is the
    ;; documented Emacs Lisp record representation and is stable.
    (aset backend 0 'gptel-mistral)
    backend))

(provide 'gptel-mistral)
;;; gptel-mistral.el ends here
