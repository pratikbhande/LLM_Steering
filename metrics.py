"""
Evaluation Metrics for Legal Text Quality Assessment
"""

import re
from typing import Dict, List
import textstat
from collections import Counter
import numpy as np


class LegalMetricsEvaluator:
    """Evaluate text quality with legal domain metrics"""
    
    def __init__(self):
        """Initialize evaluator with legal terminology dictionary"""
        
        # Legal terminology for scoring
        self.legal_terms = {
            # Contract terms
            'contract', 'agreement', 'covenant', 'stipulate', 'provision',
            'clause', 'obligation', 'indemnify', 'liability', 'warranty',
            'breach', 'termination', 'force majeure', 'arbitration',
            
            # Legal procedures
            'plaintiff', 'defendant', 'respondent', 'appellant', 'petitioner',
            'litigation', 'jurisdiction', 'venue', 'pleading', 'motion',
            'discovery', 'deposition', 'subpoena', 'testimony',
            
            # Legal reasoning
            'precedent', 'stare decisis', 'doctrine', 'statute', 'regulation',
            'ordinance', 'legislative', 'judicial', 'interpretation',
            'construction', 'jurisprudence',
            
            # Legal standards
            'negligence', 'liability', 'tortious', 'damages', 'remedy',
            'injunction', 'equitable', 'burden of proof', 'preponderance',
            'beyond reasonable doubt', 'proximate cause',
            
            # Formal language
            'pursuant', 'aforementioned', 'herein', 'thereof', 'whereby',
            'heretofore', 'hereinafter', 'notwithstanding', 'whereas',
            'therein', 'hereunder', 'ipso facto', 'prima facie',
            
            # Latin terms
            'de facto', 'de jure', 'inter alia', 'per se', 'pro rata',
            'quid pro quo', 'res judicata', 'in perpetuity',
        }
        
        # Formal connectives
        self.formal_connectives = {
            'furthermore', 'moreover', 'notwithstanding', 'consequently',
            'accordingly', 'nevertheless', 'therefore', 'thus',
            'hence', 'whereby', 'wherein', 'thereafter',
        }
        
        # Casual words to penalize
        self.casual_words = {
            'gonna', 'wanna', 'kinda', 'sorta', 'yeah', 'nah',
            'stuff', 'things', 'like', 'basically', 'literally',
            'totally', 'really', 'very', 'pretty', 'quite',
        }
    
    def calculate_legal_terminology_score(self, text: str) -> float:
        """
        Calculate percentage of legal terminology usage
        
        Args:
            text: Input text to analyze
            
        Returns:
            Score between 0-100 representing legal term density
        """
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return 0.0
        
        legal_word_count = sum(1 for word in words if word in self.legal_terms)
        return (legal_word_count / len(words)) * 100
    
    def calculate_formality_score(self, text: str) -> float:
        """
        Calculate formality score based on language patterns
        
        Args:
            text: Input text
            
        Returns:
            Formality score (0-100, higher is more formal)
        """
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return 0.0
        
        # Count formal connectives
        formal_count = sum(1 for word in words if word in self.formal_connectives)
        
        # Count casual words (negative)
        casual_count = sum(1 for word in words if word in self.casual_words)
        
        # Count passive voice constructions
        passive_patterns = [
            r'\b(is|are|was|were|be|been|being)\s+\w+ed\b',
            r'\b(shall|will|must|may)\s+be\s+\w+ed\b'
        ]
        passive_count = sum(
            len(re.findall(pattern, text.lower())) 
            for pattern in passive_patterns
        )
        
        # Calculate score
        total_words = len(words)
        formal_score = (
            (formal_count * 3) +      # Weight formal connectives heavily
            (passive_count * 2) -      # Passive voice indicates formality
            (casual_count * 5)        # Penalize casual language heavily
        ) / total_words
        
        # Normalize to 0-100
        score = max(0, min(100, (formal_score + 1) * 50))
        
        return score
    
    def calculate_readability_metrics(self, text: str) -> Dict[str, float]:
        """
        Calculate various readability metrics
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of readability scores
        """
        if not text or len(text.split()) < 3:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'gunning_fog': 0,
                'automated_readability': 0,
            }
        
        try:
            return {
                'flesch_reading_ease': textstat.flesch_reading_ease(text),
                'flesch_kincaid_grade': textstat.flesch_kincaid_grade(text),
                'gunning_fog': textstat.gunning_fog(text),
                'automated_readability': textstat.automated_readability_index(text),
            }
        except:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'gunning_fog': 0,
                'automated_readability': 0,
            }
    
    def calculate_sentence_complexity(self, text: str) -> Dict[str, float]:
        """
        Analyze sentence structure complexity
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with complexity metrics
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return {
                'avg_sentence_length': 0,
                'avg_word_length': 0,
                'complex_words_ratio': 0,
            }
        
        # Average sentence length
        sentence_lengths = [len(s.split()) for s in sentences]
        avg_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0
        
        # Average word length
        all_words = ' '.join(sentences).split()
        avg_word_length = np.mean([len(w) for w in all_words]) if all_words else 0
        
        # Complex words (3+ syllables)
        complex_words = [w for w in all_words if textstat.syllable_count(w) >= 3]
        complex_ratio = len(complex_words) / len(all_words) if all_words else 0
        
        return {
            'avg_sentence_length': avg_sentence_length,
            'avg_word_length': avg_word_length,
            'complex_words_ratio': complex_ratio * 100,
        }
    
    def detect_irac_structure(self, text: str) -> Dict[str, bool]:
        """
        Detect IRAC (Issue, Rule, Application, Conclusion) structure
        
        Args:
            text: Legal text to analyze
            
        Returns:
            Dictionary indicating presence of each component
        """
        text_lower = text.lower()
        
        # Keywords for each IRAC component
        irac_indicators = {
            'issue': [
                'issue', 'question', 'whether', 'problem', 'matter',
                'dispute', 'controversy'
            ],
            'rule': [
                'rule', 'law', 'statute', 'regulation', 'under',
                'pursuant to', 'according to', 'doctrine', 'standard'
            ],
            'application': [
                'apply', 'application', 'here', 'in this case',
                'the facts show', 'analysis', 'considering'
            ],
            'conclusion': [
                'conclusion', 'therefore', 'thus', 'consequently',
                'accordingly', 'finds', 'holds', 'concludes'
            ]
        }
        
        results = {}
        for component, keywords in irac_indicators.items():
            results[component] = any(
                keyword in text_lower for keyword in keywords
            )
        
        return results
    
    def comprehensive_evaluation(self, text: str) -> Dict:
        """
        Run comprehensive evaluation
        
        Args:
            text: Text to evaluate
            
        Returns:
            Complete evaluation report
        """
        legal_term_score = self.calculate_legal_terminology_score(text)
        formality_score = self.calculate_formality_score(text)
        readability = self.calculate_readability_metrics(text)
        complexity = self.calculate_sentence_complexity(text)
        irac = self.detect_irac_structure(text)
        
        # Calculate overall legal quality score
        # Lower Flesch Reading Ease = more complex/formal (better for legal)
        flesch_component = max(0, 100 - readability['flesch_reading_ease'])
        
        overall_score = (
            legal_term_score * 0.4 +      # 40% weight
            formality_score * 0.4 +        # 40% weight
            flesch_component * 0.2         # 20% weight
        )
        
        return {
            'overall_legal_score': round(overall_score, 2),
            'legal_terminology_score': round(legal_term_score, 2),
            'formality_score': round(formality_score, 2),
            'readability_metrics': readability,
            'complexity_metrics': complexity,
            'irac_structure': irac,
            'irac_completeness': sum(irac.values()) / len(irac) * 100,
        }
    
    def compare_texts(
        self, 
        baseline_text: str, 
        steered_text: str
    ) -> Dict:
        """
        Compare baseline and steered outputs
        
        Args:
            baseline_text: Text without steering
            steered_text: Text with steering
            
        Returns:
            Comparison report
        """
        baseline_eval = self.comprehensive_evaluation(baseline_text)
        steered_eval = self.comprehensive_evaluation(steered_text)
        
        # Calculate improvements
        improvements = {
            'legal_terminology': steered_eval['legal_terminology_score'] - baseline_eval['legal_terminology_score'],
            'formality': steered_eval['formality_score'] - baseline_eval['formality_score'],
            'overall_legal_score': steered_eval['overall_legal_score'] - baseline_eval['overall_legal_score'],
            'irac_completeness': steered_eval['irac_completeness'] - baseline_eval['irac_completeness'],
        }
        
        # Calculate percentage improvements
        improvement_percentage = {}
        for key, value in improvements.items():
            baseline_val = baseline_eval.get(key, 1)
            if baseline_val > 0:
                improvement_percentage[key] = round((value / baseline_val) * 100, 2)
            else:
                improvement_percentage[key] = 0.0
        
        return {
            'baseline': baseline_eval,
            'steered': steered_eval,
            'improvements': improvements,
            'improvement_percentage': improvement_percentage
        }


if __name__ == "__main__":
    # Test the evaluator
    evaluator = LegalMetricsEvaluator()
    
    casual_text = """
    If you break a contract, the other person can sue you. 
    Basically, you'll have to pay them back for stuff they lost.
    It's pretty straightforward - just don't break promises!
    """
    
    legal_text = """
    Upon breach of contract, the non-breaching party may pursue legal remedies.
    Pursuant to established contract law, damages shall be calculated to compensate
    for losses proximately caused by the breach. The plaintiff bears the burden
    of proving damages by a preponderance of the evidence.
    """
    
    print("📊 Casual Text Evaluation:")
    print(evaluator.comprehensive_evaluation(casual_text))
    
    print("\n📊 Legal Text Evaluation:")
    print(evaluator.comprehensive_evaluation(legal_text))
    
    print("\n📊 Comparison:")
    comparison = evaluator.compare_texts(casual_text, legal_text)
    print(f"Improvement in legal score: {comparison['improvements']['overall_legal_score']:.2f} points")