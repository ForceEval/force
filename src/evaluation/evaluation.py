"""
LLM Summary Evaluation Pipeline
Based on SOTA open-source tools and frameworks
"""

import os
import time
import logging
import json
from openai import OpenAI
from anthropic import Anthropic
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import config

# OpenTelemetry for monitoring
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter
except ImportError:
    print("OpenTelemetry not installed. Install with: pip install opentelemetry-api opentelemetry-sdk")


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Store evaluation results for a single summary"""
    timestamp: str
    summary: str
    source_text: str

    # Phase 2: Textual Quality Scores
    factual_consistency_score: Optional[float] = None
    relevance_score: Optional[float] = None
    coherence_score: Optional[float] = None
    fluency_score: Optional[float] = None

    # Phase 3: Performance Metrics
    generation_time: Optional[float] = None
    time_to_first_token: Optional[float] = None
    tokens_per_second: Optional[float] = None
    total_tokens: Optional[int] = None

    # Overall status
    passed_all_checks: bool = False
    failure_reasons: List[str] = None
    feedback_logs: Dict[str, str] = None

    def __post_init__(self):
        if self.failure_reasons is None:
            self.failure_reasons = []
        if self.feedback_logs is None:
            self.feedback_logs = {}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TelemetryTracker:
    """Phase 4: Operational & Compute Telemetry"""

    def __init__(self):
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(
            SimpleSpanProcessor(ConsoleSpanExporter())
        )
        trace.set_tracer_provider(self.tracer_provider)
        self.tracer = trace.get_tracer(__name__)

    def track_generation(self, func):
        """Decorator to track generation metrics"""
        def wrapper(*args, **kwargs):
            with self.tracer.start_as_current_span("generation") as span:
                start_time = time.time()
                result = func(*args, **kwargs)
                end_time = time.time()

                generation_time = end_time - start_time
                span.set_attribute("generation_time", generation_time)

                return result, generation_time
        return wrapper


class TextualQualityEvaluator:
    """Phase 2: Evaluating Core Textual Qualities"""

    def __init__(self):
        logger.info("Initializing OpenAI Evaluation Client...")
        self.judge_model = config.DEFAULT_MODEL_CONFIG.judge_model
        self._init_models()

    def _init_models(self):
        """Initialize the OpenAI, Anthropic, or Local client"""
        # Check if we are using an Anthropic model
        if "claude" in self.judge_model.lower():
            logger.info("Claude model detected. Initializing Anthropic client...")
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                logger.warning("ANTHROPIC_API_KEY not found in environment variables.")
                
            self.anthropic_client = Anthropic(api_key=api_key)
            logger.info("Anthropic client configured successfully.")
        else:
            # Default OpenAI behavior
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.warning("OPENAI_API_KEY not found in environment variables.")
                
            self.client = OpenAI(
                api_key=api_key,
            )
            logger.info("OpenAI client configured successfully.")

    def _chunk_text(self, text: str, max_words: int = 110) -> list:
        """Split text into chunks that respect sentence boundaries."""
        import re
        text = str(text)
        # Break pathological long tokens (e.g. base64 strings)
        text = re.sub(r'(\S{100})', r'\1 ', text)

        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        if not sentences:
            return [""]

        chunks, current, current_len = [], [], 0
        for sent in sentences:
            sent_len = len(sent.split())
            if current_len + sent_len > max_words and current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            current.append(sent)
            current_len += sent_len

        if current:
            chunks.append(" ".join(current))

        return chunks if chunks else [""]

    def evaluate_with_judge(self, summary: str, source: str, dimension: str, domain_profile: dict = None) -> dict:
        """Use Judge LLM to generate strict JSON feedback for Relevancy, Coherence, and Factual Consistency"""
        if not self.judge_model:
            logger.warning("Judge LLM not available")
            return {"score": 0.0, "passed": False, "actionable_feedback": "Judge LLM unavailable."}

        # Safely extract domain context
        domain_format = domain_profile.get("format", "summary") if domain_profile else "summary"
        domain_task = domain_profile.get("task", "Summarize the text.") if domain_profile else "Summarize the text."

        # Safeguard: Truncate source text to a reasonable length to prevent tokenization overflow.
        safe_source = " ".join(source.split()[:4000]) # roughly 4000 words (~6000 tokens)
        
        prompts = {
    'relevance': f"""###Task Description:
You are a balanced and calibrated expert evaluator. An instruction, a response to evaluate, and a score rubric are given.
1. Evaluate fairly and accurately. Focus solely on whether the content selected for inclusion is pertinent and important — do not penalize for omissions or verbosity.
2. Write detailed feedback that identifies which included content is well-chosen, flags any content that is off-topic or absent from the source, and flags any included content that is on-topic but of trivial importance relative to the source's central message.
3. The output format should look as follows: "Feedback: {{write a feedback for criteria}} [RESULT] {{an integer number between 0 and 100}}"

###The instruction to evaluate:
Evaluate the relevance of the following {domain_format} — that is, whether the content it chose to include is important and pertinent to the source text's central topic and purpose. Do not penalize for what is omitted or for length; evaluate only the appropriateness of what is present.

This dimension covers two distinct failure modes, penalized separately:
- Topic drift: The {domain_format} includes content that is off-topic or not present in the source text.
- Importance failure: Among the content the {domain_format} includes, a disproportionate amount of space is given to peripheral or low-importance details relative to the source's central message. Apply this deduction based on the ratio of low-importance to high-importance content within what is actually included — do not deduct simply because important content is absent.

Context: The author was specifically instructed to: "{domain_task}"
Source text: {safe_source}

###Response to evaluate:
{summary}

###Score Rubric (0 to 100 Scale):
All deductions are additive. If the total exceeds 100, the score is 0. Apply deductions from each category independently — do not double-penalize the same passage under both categories. Evaluate only this dimension; do not carry over or compensate for failures belonging to other dimensions (e.g., factual accuracy, fluency).

Topic Drift (off-topic or absent content):
- Deduct 35–40 points if the {domain_format} is predominantly focused on content that is off-topic or absent from the source text.
- Deduct 15–20 points if one or more significant passages cover content not present in or clearly tangential to the source.
- Deduct up to 5 points if a single sentence references something loosely connected to the source but not actually in it.

Importance Failure (on-topic but low-value content, judged by proportion of included space):
- Deduct 15–20 points if, among the content included, the majority of space is allocated to peripheral or minor source details — meaning that high-importance content from the source is either entirely absent from the {domain_format} or present but given substantially less space than low-importance details.
- Deduct 5–10 points if a noticeable portion of included content covers low-importance source details that do not serve the source's core message, even if core content is also adequately represented.
- Deduct up to 3 points if a single sentence includes a trivial detail that adds little value.

Minimum possible score is 0.

###Output Instructions:
For each deduction, quote the specific passage from the {domain_format}, identify which failure mode it represents (topic drift or importance failure), and explain why it does not serve the source's central purpose. Then output the final score using the strict format: [RESULT] {{number}}

###Feedback:""",

    'coherence': f"""###Task Description:
You are a balanced and calibrated expert evaluator. An instruction, a response to evaluate, and a score rubric are given.
1. Evaluate fairly and accurately. Reward genuine quality and only deduct for clear, demonstrable issues — do not manufacture criticism.
2. Write detailed feedback that identifies specific coherence strengths and any actual weaknesses found, with quoted evidence.
3. The output format should look as follows: "Feedback: {{write a feedback for criteria}} [RESULT] {{an integer number between 0 and 100}}"

###The instruction to evaluate:
Evaluate the coherence and logical flow of the following {domain_format}. Consider three distinct aspects:
- Connectivity: Whether individual sentences and ideas link to each other through clear transitions, consistent references, or explicit logical connectors. Flag missing transitions, ambiguous pronoun or noun-phrase references, or implicit logical jumps the reader must supply.
- Progression: Whether the sequence of ideas reflects a structured, purposeful order — either following the source's own logic or a defensible alternative structure (e.g., most-important-first).
- Unity: Whether the {domain_format} reads as a single coherent piece rather than a set of loosely assembled statements. Flag cases where the {domain_format} lacks a discernible through-line, or shifts register or focus without justification.

Boundary note: Do not deduct for grammatical awkwardness or phrasing style — those belong to the fluency dimension. However, if syntactic confusion directly creates a logical gap (i.e., the reader cannot determine what a sentence is asserting or how it connects to the next), treat this as a connectivity failure and apply the deduction here. Note the overlap explicitly in your feedback.

Context: The author was specifically instructed to: "{domain_task}"
Source text: {safe_source}

###Response to evaluate:
{summary}

###Score Rubric (0 to 100 Scale):
All deductions are additive. If the total exceeds 100, the score is 0. Apply deductions only for issues that are clearly present. Evaluate only this dimension; do not carry over failures belonging to other dimensions.

Connectivity failures:
- Deduct 10–15 points for multiple noticeable connectivity failures: unclear or absent transitions in several places, or multiple implicit logical jumps the reader must supply.
- Deduct 5–10 points for a single clear connectivity failure: one abrupt topic shift, one implicit logical jump, or one ambiguous reference that disrupts the flow.
- Deduct up to 3 points for a minor connectivity weakness — a transition that is present but weak, or a reference that is slightly unclear but resolvable in context.

Progression failures:
- Deduct 10–15 points if the sequence of ideas is hard to follow or appears arbitrary — no discernible logic governs the ordering.
- Deduct 5–10 points if the progression is mostly sound but contains one section where the ordering is unclear or counterproductive.
- Deduct up to 3 points for a minor progression lapse — a single idea placed slightly out of order that a reader notices but can compensate for.

Unity failures:
- Deduct 10–15 points if the {domain_format} reads as a collection of disconnected statements with no discernible through-line, or shifts register or focus so sharply that it functions as two or more separate pieces.
- Deduct 5–10 points if the {domain_format} mostly coheres but contains a passage that sits apart from the rest without clear integration.
- Deduct up to 3 points for a minor unity lapse — one sentence or phrase that feels loosely connected to surrounding text but does not break the overall reading experience.

Cumulative severity override:
- If all three aspects (connectivity, progression, and unity) independently warrant deductions of 10 or more points each, apply an additional 5–10 point deduction to reflect that the combined effect degrades comprehension beyond what the individual deductions capture.

Minimum possible score is 0.

###Output Instructions:
For each deduction, quote the specific passage(s) exhibiting the issue, identify which aspect is affected (connectivity, progression, or unity), and explain the failure. If the cumulative override applies, state why. Then output the final score using the strict format: [RESULT] {{number}}

###Feedback:""",

    'factual_consistency': f"""###Task Description:
You are a balanced and calibrated expert evaluator. An instruction, a response to evaluate, and a score rubric are given.
1. Evaluate fairly and accurately. Only deduct for errors that are clearly demonstrable by comparing the {domain_format} against the source text — do not penalize omissions or infer errors from ambiguity.
2. Write detailed feedback that cites specific sentences from the {domain_format} and their corresponding source evidence (or lack thereof).
3. The output format should look as follows: "Feedback: {{write a feedback for criteria}} [RESULT] {{an integer number between 0 and 100}}"

###The instruction to evaluate:
Evaluate the factual consistency of the following {domain_format} — that is, whether every claim it makes is directly supported by and does not contradict the source text.
Context: The author was specifically instructed to: "{domain_task}"
Source text: {safe_source}

###Response to evaluate:
{summary}

###Score Rubric (0 to 100 Scale):
All deductions are additive. If the total exceeds 100, the score is 0. The four tiers below are mutually exclusive per error instance — classify each identifiable error into exactly one tier and apply only that tier's deduction. Do not apply multiple tiers to the same passage. Evaluate only this dimension; do not carry over failures belonging to other dimensions.

Tier 1 — Hallucination or direct contradiction (30–40 points per instance):
An invented detail with no basis in the source, or a claim that directly contradicts a key fact stated in the source. To apply: quote the claim from the {domain_format} and confirm that no supporting basis exists anywhere in the source text. If a distorted claim has any grounding in the source, classify it as Tier 2 instead.

Tier 2 — Distortion (10–15 points per instance):
A claim that is grounded in the source but concretely misrepresents it. To apply, you must: (a) quote the specific claim from the {domain_format}, (b) quote the specific source passage it distorts, and (c) state the concrete factual difference in meaning between the two. Do not apply this tier based on predicted reader interpretation alone, and do not apply it to any claim already classified as Tier 1.

Tier 3 — Minor inaccuracy (up to 20 points total, pooled):
Small but concretely wrong details, such as a slightly wrong number, a misattributed detail, or a conflated event — errors that produce a different factual understanding of the source, even if not dramatically so. Apply as a single pooled deduction across all qualifying instances. To distinguish from Tier 4: a minor inaccuracy produces a concretely different factual understanding; a negligible imprecision does not.

Tier 4 — Negligible imprecision (up to 5 points total, pooled):
A rewording or slight generalization that loses some precision but does not produce a different factual understanding of the source event or claim. Apply as a single pooled deduction. If the imprecision crosses into producing a different factual understanding, reclassify as Tier 3.

Minimum possible score is 0.

###Output Instructions:
For each deduction, quote the specific claim from the {domain_format} and the contradicting or unsupported source passage. State which tier applies and why, including why adjacent tiers were not chosen. For Tier 2, you must quote both the claim and the source passage and state the concrete factual difference. Then output the final score using the strict format: [RESULT] {{number}}

###Feedback:""",

    'fluency': f"""###Task Description:
You are a balanced and calibrated expert evaluator. An instruction, a response to evaluate, and a score rubric are given.
1. Evaluate fairly and accurately against the baseline that most LLM-generated text is grammatically correct and readable. Reserve high deductions for genuine, demonstrable problems.
2. Write detailed feedback that identifies specific fluency strengths and any actual weaknesses with quoted evidence.
3. The output format should look as follows: "Feedback: {{write a feedback for criteria}} [RESULT] {{an integer number between 0 and 100}}"

###The instruction to evaluate:
Evaluate the fluency of the following {domain_format} — that is, whether it reads naturally, is grammatically correct, and flows smoothly as written prose. This dimension covers surface-level language quality: grammar, syntax, word choice, sentence variety, and the smoothness of phrasing. It does not cover logical structure or content accuracy — those belong to the coherence and factual consistency dimensions respectively.

Boundary note: If flat or repetitive phrasing makes the prose harder to read but does not obscure logical relationships between ideas, treat it as a fluency issue and deduct here. If a passage is structurally incoherent — ideas are genuinely disconnected or sequenced illogically — that belongs to the coherence dimension even if the surface language is grammatically correct. When in doubt, apply the deduction here only if the problem could be resolved by rewriting the sentence's language without changing the order of ideas.

Context: The author was specifically instructed to: "{domain_task}"

###Response to evaluate:
{summary}

###Score Rubric (0 to 100 Scale):
Place the score within the anchor band that best describes the {domain_format}, then apply fine-grained adjustment within that band using the sub-rules below. Evaluate only this dimension; do not carry over failures belonging to other dimensions.

- 90–100: Reads naturally and fluently. At most one trivial awkward phrase. No grammatical errors. Sentence structures are appropriately varied.

- 75–89: Clearly readable and mostly natural, but a careful reader would notice one or more of the following issues. Use these sub-rules to place the score within the band:
  — Grammar errors only (no variety issues): score in the upper portion of the band (83–89).
  — Sentence variety issues only — several sentences share the same opening construction or syntactic pattern, but grammar is clean: score in the lower portion of the band (75–82).
  — Both grammar errors and variety issues present: score at or near the floor of the band (75–78).

- 50–74: Understandable but effortful to read. Pervasive awkward phrasing, inconsistent grammar, or syntactic problems that interrupt the reading experience in multiple places. Highly repetitive sentence structure throughout the entire {domain_format} — where virtually every sentence follows an identical pattern — can place a score in this range even without grammar errors, if it substantially degrades the reading experience.

- 25–49: Difficult to read. Major grammatical errors or phrasing so unnatural that meaning is sometimes obscured.

- 0–24: Largely unreadable. The text is incoherent, nonsensical, or so error-ridden that it fails as prose.

Minimum possible score is 0.

###Output Instructions:
Identify the anchor band that best fits the {domain_format} and state why. For scores in the 75–89 band, explicitly identify whether the issue is grammar, variety, or both, and show how this placement follows the sub-rules. Quote specific evidence justifying the placement and any fine-grained adjustment within the band. Output the final score using the strict format: [RESULT] {{number}}

###Feedback:"""
}

        prompt = prompts.get(dimension, prompts['relevance'])

        try:
            # Check if the model is an Anthropic Claude model
            if "claude" in config.DEFAULT_MODEL_CONFIG.judge_model.lower():
                response = self.anthropic_client.messages.create(
                    model=config.DEFAULT_MODEL_CONFIG.judge_model,
                    max_tokens=4096, # Anthropic requires max_tokens to be explicitly set
                    temperature=0.0, # Keep it greedy for evaluation consistency
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                response_text = response.content[0].text
            else:
                # Make the call to OpenAI
                response = self.client.chat.completions.create(
                    model=config.DEFAULT_MODEL_CONFIG.judge_model,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0, # Keep it greedy for evaluation consistency
                )
                response_text = response.choices[0].message.content
            
            import re
            score = 0.0
            feedback = "No feedback provided."

            # 1. Flexible regex to find the result tag and the score. Matches any number now (e.g., [RESULT] 85, [result] 100, RESULT: 40.5)
            score_pattern = re.compile(r'(?:\[\s*RESULT\s*\]|RESULT\s*:)[*\s]*(\d+(?:\.\d+)?)', re.IGNORECASE)
            score_matches = list(score_pattern.finditer(response_text))

            if score_matches:
                # Extract the LAST match to ensure we get the final overall score
                last_match = score_matches[-1]
                
                # Normalize the 0-100 score to a 0.0-1.0 scale
                score = float(last_match.group(1)) / 100.0
                
                # Extract everything before the final score match as the raw feedback
                raw_feedback = response_text[:last_match.start()].strip()
                
            else:
                # 2. Fallback: Check if a valid number just sits at the very end of the generated text.
                fallback_pattern = re.compile(r'(\d+(?:\.\d+)?)[.\s*]*$', re.IGNORECASE)
                fallback_match = fallback_pattern.search(response_text)
                
                if fallback_match:
                    score = float(fallback_match.group(1)) / 100.0
                    raw_feedback = response_text[:fallback_match.start()].strip()
                else:
                    print(f"Dimension: {dimension}, Parsed Score: 0.00, Feedback: FAILED TO PARSE - {response_text}")
                    return {
                        "score": 0.0, 
                        "passed": False, 
                        "actionable_feedback": f"Failed to parse output. Missing valid score indicator. Raw output: {response_text}"
                    }

            # 3. Clean up the Feedback string by removing any leading "Feedback:" tag and trimming whitespace.
            feedback = re.sub(r'^\s*Feedback\s*:\s*', '', raw_feedback, flags=re.IGNORECASE).strip()
            print(f"Dimension: {dimension}, Parsed Score: {score:.2f}, Feedback: {feedback}")
            
            # If the feedback is entirely empty after cleaning, provide a default
            if not feedback:
                feedback = "Score extracted, but no detailed feedback was provided by the judge."

            # Fetch threshold safely
            threshold = getattr(config.ThresholdConfig, f"min_{dimension}", 0.4)
            passed = score >= threshold
            
            return {
                "score": score,
                "passed": passed,
                "actionable_feedback": feedback
            }

        except Exception as e:
            logger.error(f"Judge-LLM evaluation failed for {dimension}: {e}")
            return {"score": 0.0, "passed": False, "actionable_feedback": f"Evaluation error: {str(e)}"}

    def evaluate_all(self, summary: str, source: str, 
                     reference: Optional[str] = None) -> Dict[str, Any]:
        """Run all textual quality evaluations"""
        results = {}

        fact_eval = self.evaluate_with_judge(
            summary, source, 'factual_consistency'
        )
        results['factual_consistency_score']    = fact_eval['score']
        results['factual_consistency_feedback'] = fact_eval['actionable_feedback']

        relevance_eval = self.evaluate_with_judge(
            summary, source, 'relevance'
        )
        results['relevance_score']              = relevance_eval['score']
        results['relevance_feedback']           = relevance_eval['actionable_feedback']

        coherence_eval = self.evaluate_with_judge(
            summary, source, 'coherence'
        )
        results['coherence_score']              = coherence_eval['score']
        results['coherence_feedback']           = coherence_eval['actionable_feedback']

        # Fluency
        fluency_eval = self.evaluate_with_judge(
            summary, source, 'fluency'
)
        results['fluency_score'] = fluency_eval['score']
        results['fluency_feedback'] = fluency_eval['actionable_feedback']

        return results


class SummaryEvaluationPipeline:
    """Main pipeline orchestrating all evaluation phases"""

    def __init__(self, enable_telemetry: bool = True):
        """
        Initialize the evaluation pipeline

        Args:
            enable_telemetry: Enable Phase 4 telemetry tracking
        """
        logger.info("Initializing Summary Evaluation Pipeline")

        # Phase 1: Orchestration & Text Quality
        logger.info("Initializing Textual Quality Evaluator...")
        self.textual_evaluator = TextualQualityEvaluator()

        # Phase 2: Telemetry
        self.enable_telemetry = enable_telemetry
        if enable_telemetry:
            self.telemetry = TelemetryTracker()

        logger.info("Pipeline initialization complete")

    def evaluate_summary(self, summary: str, source_text: str) -> EvaluationResult:
        """A simplified evaluation for offline testing (without LangGraph)"""
        result = EvaluationResult(
            timestamp=datetime.now().isoformat(),
            summary=summary,
            source_text=source_text,
        )

        p_config = config.DEFAULT_PIPELINE_CONFIG
        def skipped_eval(name):
             return {'score': 0.0, 'passed': True, 'actionable_feedback': f'{name} evaluation disabled.'}

        # Judge-LLM Quality Checks (Conditional)
        rel_eval = self.textual_evaluator.evaluate_with_judge(summary, source_text, 'relevance') if p_config.enable_relevance else skipped_eval('Relevance')
        coh_eval = self.textual_evaluator.evaluate_with_judge(summary, source_text, 'coherence') if p_config.enable_coherence else skipped_eval('Coherence')
        fact_eval = self.textual_evaluator.evaluate_with_judge(summary, source_text, 'factual_consistency') if p_config.enable_factual_consistency else skipped_eval('Factual Consistency')
        fluency_eval = self.textual_evaluator.evaluate_with_judge(summary, source_text, 'fluency') if p_config.enable_fluency else skipped_eval('Fluency')

        result.relevance_score = rel_eval['score']
        result.coherence_score = coh_eval['score']
        result.factual_consistency_score = fact_eval['score']
        result.fluency_score = fluency_eval['score']
        
        result.passed_all_checks = rel_eval['passed'] and coh_eval['passed'] and fact_eval['passed'] and fluency_eval['passed']
        
        if not result.passed_all_checks:
            if p_config.enable_relevance and not rel_eval['passed']: result.failure_reasons.append("Relevance Failed")
            if p_config.enable_coherence and not coh_eval['passed']: result.failure_reasons.append("Coherence Failed")
            if p_config.enable_factual_consistency and not fact_eval['passed']: result.failure_reasons.append("Factual Consistency Failed")
            if p_config.enable_fluency and not fluency_eval['passed']: result.failure_reasons.append("Fluency Failed")

        return result

    def save_results(self, results: List[EvaluationResult], filepath: str):
        """Save evaluation results to JSON file"""
        with open(filepath, 'w') as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        logger.info(f"Results saved to {filepath}")

def main():
    """Example usage of the pipeline"""

    # Initialize pipeline
    pipeline = SummaryEvaluationPipeline(enable_telemetry=True)

    # Example test case
    source_text = """
    Climate change is one of the most pressing challenges facing humanity today. 
    Rising global temperatures, melting ice caps, and extreme weather events are 
    all consequences of increased greenhouse gas emissions. Scientists worldwide 
    agree that immediate action is needed to reduce carbon emissions and transition 
    to renewable energy sources. The Paris Agreement represents a global commitment 
    to limit temperature increases to well below 2 degrees Celsius.
    """

    summary = """
    Climate change poses a major threat with rising temperatures and extreme weather. 
    Scientists call for urgent action to cut emissions and adopt renewable energy, 
    as outlined in the Paris Agreement's goal to limit warming below 2°C.
    """

    reference = """
    Climate change is a critical global challenge characterized by rising temperatures, 
    melting ice, and severe weather patterns due to greenhouse gas emissions. 
    The scientific community emphasizes the urgent need for emission reductions 
    and renewable energy adoption, with the Paris Agreement targeting temperature 
    increases below 2°C.
    """

    # Run evaluation
    result = pipeline.evaluate_summary(
        summary=summary,
        source_text=source_text,
        reference_summary=reference
    )

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Passed: {result.passed_all_checks}")
    print(f"\nQuality Scores:")
    print(f"  Factual Consistency: {result.factual_consistency_score:.3f}" if result.factual_consistency_score else "  Factual Consistency: N/A")
    print(f"  Relevance: {result.relevance_score:.3f}" if result.relevance_score else "  Relevance: N/A")
    print(f"  Coherence: {result.coherence_score:.3f}" if result.coherence_score else "  Coherence: N/A")
    print(f"  Fluency: {result.fluency_score:.3f}" if result.fluency_score else "  Fluency: N/A")
    print(f"\nSecurity:")
    if result.failure_reasons:
        print(f"\nFailure Reasons: {', '.join(result.failure_reasons)}")


if __name__ == "__main__":
    main()
