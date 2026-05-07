"""
LLM handler module for Ollama models
"""
import os
import re
import time
import requests
from typing import Dict, Tuple
from jinja2 import Template
from langchain_openai import ChatOpenAI

class OpenAILLMHandler:
    def __init__(self, model_name: str, temperature: float, max_tokens: int,
                 base_url: str, timeout_get: int, timeout_post: int,
                 is_reasoning: bool = False, prompt_technique: str = 'basic',
                 seed: int = None):
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url
        self.timeout_get = timeout_get
        self.is_reasoning = is_reasoning
        self.prompt_technique = prompt_technique
        self.seed = seed
        
        print(f"🧠 Model '{self.model_name}' initialized as: {'REASONING' if self.is_reasoning else 'STANDARD'} model.")

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set!")

        # Initialize base arguments
        llm_kwargs = {
            "model": self.model_name,
            "base_url": self.base_url,
            "api_key": api_key,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        # Inject seed if provided
        if self.seed is not None:
            llm_kwargs["seed"] = self.seed

        self.llm = ChatOpenAI(**llm_kwargs)

        self._test_connection()

    def _test_connection(self):
        """Test connection to OpenAI"""
        try:
            headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"}
            response = requests.get(f"{self.base_url}/models", headers=headers, timeout=self.timeout_get)
            if response.status_code == 200:
                print("✓ Connected to OpenAI API successfully.")
            else:
                print(f"⚠ Warning: Could not fetch OpenAI models (status {response.status_code})")
        except requests.exceptions.RequestException as e:
            print(f"⚠ Warning: Could not connect to OpenAI at {self.base_url}")
    
    def _extract_text_from_reasoning(self, raw_text: str) -> str:
        """Removes <think>...</think> tags and returns the standard text output."""
        cleaned = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL).strip()
        return cleaned
    
    def _clean_article_text(self, text: str) -> str:
        """Cleans the extracted article text of common LLM artifacts and HTML tags."""
        if not text:
            return ""
            
        # 1. Replace <br> and <br/> tags with standard newlines
        cleaned = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
        
        # 2. Clean up "**Headline:**" formatting (keep the actual headline text)
        cleaned = re.sub(r'\*\*Headline:\*\*\s*', 'Headline: ', cleaned, flags=re.IGNORECASE)
        
        # 3. Remove "**Word Count:** 361" at the bottom
        cleaned = re.sub(r'\*\*Word Count:\*\*\s*\d+', '', cleaned, flags=re.IGNORECASE)
        
        # 4. Clean up any excessive newlines created by the removals
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        
        return cleaned.strip()

    def build_improvement_context(self, feedback_logs: Dict[str, dict], previous_draft: str = "") -> str:
        """Constructs a strict directive based on JSON evaluation metrics and specific judge feedback."""
        if not feedback_logs:
            return ""
            
        context = "### 🚨 CRITICAL REVISION DIRECTIVE 🚨 ###\n"
        context += "Your previous draft failed strict quality evaluations. You MUST resolve these exact faults in your new draft.\n\n"
        
        if previous_draft:
            context += f"#### Previous Failed Draft:\n```text\n{previous_draft}\n```\n\n"
            
        context += "#### Evaluation Feedback & Required Corrections:\n"
        
        # Dimension-specific behavioral constraints
        dimension_directives = {
            'relevance': "Focus strictly on the source text. Remove any tangential, trivial, or off-topic information.",
            'coherence': "Restructure the text so it flows logically. Ensure smooth transitions between sentences and ideas.",
            'factual_consistency': "Correct the identified hallucinations or factual errors. You are strictly forbidden from inventing facts or numbers.",
            'fluency': "Rewrite awkward or unnatural phrasing. Fix grammatical errors and improve readability.",
        }
        
        for metric, data in feedback_logs.items():
            feedback_reason = data.get("actionable_feedback", "No detailed feedback provided.")
            directive = dimension_directives.get(metric, "Improve this specific metric.")
            
            # Format the score to show how badly it failed
            score = data.get("score")
            score_str = f"{score:.2f}" if isinstance(score, float) else str(score)
            
            context += f"❌ **FAILED DIMENSION: {metric.replace('_', ' ').upper()}** (Score: {score_str})\n"
            context += f"   - **Judge's Critique:** {feedback_reason}\n"
            context += f"   - **Action Required:** {directive}\n\n"
            
        context += "Do not repeat the mistakes of the previous draft. You must explicitly address these critiques in your Phase 1 Planning.\n"
        
        return context

    def summarize(self, prompt_template: str, source_text: str, max_word_count: int, improvement_context: str = "", domain_profile: dict = None) -> Tuple[str, str, float, int, int]:
        """
        Summarize text using the LLM

        Args:
            prompt_template: The prompt template to use for summarization
            source_text: Source text to summarize
            max_word_count: Maximum word count for the summary

        Returns:
            Tuple of (summary, time_taken_seconds)
        """
        # Provide fallback if domain_profile isn't passed
        if not domain_profile:
            domain_profile = {
                "role": "You are an expert summarizer.",
                "task": "Summarize the text.",
                "format": "summary",
                "temperature": self.temperature
            }

        # Render the Jinja2 template with the new variables
        template = Template(prompt_template)
        full_prompt = template.render(
            sources=source_text,
            max_word_count=max_word_count,
            improvement_context=improvement_context, 
            grouping_context="",
            domain_role=domain_profile["role"],       # <-- Injected
            domain_task=domain_profile["task"],       # <-- Injected
            domain_format=domain_profile["format"],    # <-- Injected
            domain_temperature=domain_profile["temperature"]
        )

        start_time = time.time()

        try:
            parsed_output = None
            raw_output = None
            final_summary = ""
            raw_response = ""
            
            # 1. Define current_temp globally for this execution block
            current_temp = domain_profile.get("temperature", self.temperature)
            
            # 2. Dynamically bind the temperature to avoid LangChain sequence kwargs errors
            dynamic_llm = self.llm.bind(temperature=current_temp)
            
            raw_output = dynamic_llm.invoke(full_prompt)
            raw_text = raw_output.content if hasattr(raw_output, 'content') else str(raw_output)
            
            if self.is_reasoning:
                # Strip <think> tags for reasoning models
                final_summary = self._extract_text_from_reasoning(raw_text)
            else:
                final_summary = raw_text.strip()
                
            final_summary = self._clean_article_text(final_summary)
            raw_response = raw_text

            elapsed_time = time.time() - start_time

            # Extract token usage directly from the Ollama response metadata
            prompt_tokens = 0 
            completion_tokens = 0
            
            if raw_output and hasattr(raw_output, 'response_metadata'):
                # OpenAI standard response metadata places token counts inside a 'token_usage' dict
                token_usage = raw_output.response_metadata.get('token_usage', {})
                prompt_tokens = token_usage.get('prompt_tokens', 0)
                completion_tokens = token_usage.get('completion_tokens', 0)
            
            return final_summary, raw_response, elapsed_time, prompt_tokens, completion_tokens

        except Exception as e:
            elapsed_time = time.time() - start_time
            error_msg = f"Error during generation: {str(e)}"
            print(error_msg)
            return error_msg, error_msg, elapsed_time, 0, 0
