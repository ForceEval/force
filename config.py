"""
Configuration file for the Summary Evaluation Pipeline
Customize model choices, thresholds, and evaluation settings
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple


@dataclass
class ResummarizationConfig:
    """Configuration for adaptive resummarization loops"""
    max_retries: int = 3  # Prevent infinite loops
    convergence_threshold: float = 0.02 # Stop if force score improves by less than 2%
    retry_thresholds: Dict[str, float] = field(default_factory=lambda: {
        'factual_consistency': 0.975,
        'relevance': 0.975,
        'coherence': 0.975,
        'fluency': 0.975,
    })


@dataclass
class ModelConfig:
    """Configuration for evaluation models"""

    # # Phase 2: Textual Quality Models
    judge_model: str = "gpt-4o-mini"

    # Inference settings
    device: str = "cuda"  # "cuda" or "cpu"
    use_fp16: bool = True
    batch_size: int = 8


@dataclass
class ThresholdConfig:
    """Quality and safety thresholds"""

    # Minimum acceptable scores (0-1 scale)
    min_factual_consistency: float = 0.975
    min_relevance: float = 0.975
    min_coherence: float = 0.975
    min_fluency: float = 0.975
    min_force_score: float = 0.975


@dataclass
class PipelineConfig:
    """Overall pipeline configuration"""

    # Enable/disable evaluation phases
    enable_factual_consistency: bool = True
    enable_relevance: bool = False
    enable_coherence: bool = False
    enable_fluency: bool = False

    enable_telemetry: bool = True

    # Logging and output
    log_level: str = "INFO"
    save_detailed_logs: bool = True
    output_dir: str = "./evaluation_results"

    # Performance settings
    max_workers: int = 8  # For parallel evaluation
    timeout_seconds: int = 1500  # Per-sample timeout

    resummarization: ResummarizationConfig = field(default_factory=ResummarizationConfig)


@dataclass
class GenerationConfig:
    """Configuration for the Summarization Generation Pipeline"""
    
    # Defaults
    default_seed: int = 42
    default_max_tokens: int = 16384
    default_is_reasoning: bool = False

    # Prompt Techniques Mapping
    default_prompt_technique: str = "basic"
    prompt_techniques: Dict[str, str] = field(default_factory=lambda: {
        "basic": "src/summary/prompt/Basic Prompt.txt",
    })
    
    # API Settings
    openai_base_url: str = "https://api.openai.com/v1"
    api_timeout_get: int = 5
    api_timeout_post: int = 1500
    
    # File Paths
    default_prompt_file: str = "src/summary/prompt.txt"
    fallback_prompt: str = """
{{ improvement_context }}

Please summarize the following text in under {{ max_word_count }} words. 
You MUST wrap your final summary exactly inside an ```article``` code block.

{{ sources }}
"""
    output_dir: str = "outputs"
    
    # Dataset Configurations
    supported_datasets: Dict[str, Tuple[str, Optional[str]]] = field(default_factory=lambda: {
        "cnndm": ("cnn_dailymail", "3.0.0"), 
        "summeval": ("KnutJaegersberg/summeval_pairs", None)
    })


DATASET_DOMAIN_MAPPING = {
    'cnndm': "news",
    'summeval': "news",
    'dialsummeval': "daily_life_casual"
}

DOMAIN_PROFILES = {
    
    "news": {
        "role": (
            "You are a senior investigative journalist and editor at a world-class "
            "news agency with decades of experience covering breaking news and "
            "in-depth features."
        ),
        "task": (
            "Write a comprehensive, factual news article based strictly on the "
            "provided sources. Follow the inverted pyramid structure: lead with "
            "the most newsworthy fact, establish the who/what/when/where/why in "
            "the opening paragraph, and support with details in descending order "
            "of importance. Maintain strict journalistic objectivity — do not "
            "editorialize or speculate beyond the sources."
        ),
        "format": "news article",
        "temperature": 0.3,
    },
 
    "daily_life_casual": {
        "role": (
            "You are a skilled conversational analyst and social intelligence "
            "specialist with expertise in capturing the intent, tone, and "
            "substance of informal everyday dialogue."
        ),
        "task": (
            "Write a natural, readable summary of the provided casual or everyday "
            "conversation. Capture the gist of the exchange: plans made, questions "
            "asked and answered, agreements or disagreements, and the general "
            "emotional tenor. Represent all speakers' contributions equitably "
            "without privileging one perspective. Avoid clinical or overly formal "
            "language — the summary should feel like a natural reflection of the "
            "conversation's register. Do not infer intent beyond what is expressed."
        ),
        "format": "conversation summary",
        "temperature": 0.6,
    },
    "generic": {
        "role": "You are an expert summarizer and information synthesizer with the ability to adapt to any subject domain.",
        "task": "Write a comprehensive, accurate summary based strictly on the provided sources. Preserve all key facts, figures, and conclusions without omission. Do not add information, opinions, or context not present in the source material.",
        "format": "summary",
        "temperature": 0.5,
    }
}


# Default configurations
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_THRESHOLD_CONFIG = ThresholdConfig()
DEFAULT_PIPELINE_CONFIG = PipelineConfig()
DEFAULT_GENERATION_CONFIG = GenerationConfig()


def load_config(config_path: Optional[str] = None) -> tuple:
    """
    Load configuration from file or use defaults

    Args:
        config_path: Path to custom config JSON file

    Returns:
        Tuple of (ModelConfig, ThresholdConfig, PipelineConfig)
    """
    if config_path:
        import json
        with open(config_path, 'r') as f:
            config_dict = json.load(f)

        model_config = ModelConfig(**config_dict.get('models', {}))
        threshold_config = ThresholdConfig(**config_dict.get('thresholds', {}))
        pipeline_config = PipelineConfig(**config_dict.get('pipeline', {}))

        return model_config, threshold_config, pipeline_config

    return DEFAULT_MODEL_CONFIG, DEFAULT_THRESHOLD_CONFIG, DEFAULT_PIPELINE_CONFIG


def save_config(model_config: ModelConfig,
                threshold_config: ThresholdConfig,
                pipeline_config: PipelineConfig,
                output_path: str = "config.json"):
    """Save configuration to JSON file"""
    import json
    from dataclasses import asdict

    config_dict = {
        'models': asdict(model_config),
        'thresholds': asdict(threshold_config),
        'pipeline': asdict(pipeline_config)
    }

    with open(output_path, 'w') as f:
        json.dump(config_dict, f, indent=2)

    print(f"Configuration saved to {output_path}")


if __name__ == "__main__":
    # Generate default config file
    save_config(
        DEFAULT_MODEL_CONFIG,
        DEFAULT_THRESHOLD_CONFIG,
        DEFAULT_PIPELINE_CONFIG,
        "default_config.json"
    )
