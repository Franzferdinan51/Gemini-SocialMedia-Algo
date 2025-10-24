from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import math
from datetime import datetime, timedelta
import re


@dataclass
class UserProfile:
    """Represents a user's profile and behavior patterns"""
    id: str
    preferences: Dict[str, float]  # Updated preferences based on behavior
    engagement_history: List[str]  # IDs of previously engaged content
    topics_interest: Dict[str, float]  # Interest level in different topics
    preferred_authors: Dict[str, float]  # Preferred authors (positive bias)


class ContextualRelevanceScorer:
    """Scores content relevance based on various contextual factors"""
    
    def __init__(self):
        self.context_weights = {
            'time_of_day': 0.1,
            'user_location': 0.15,
            'device_type': 0.05,
            'trending_topics': 0.2,
            'social_context': 0.15  # Who else is engaging with this content
        }
    
    def calculate_contextual_relevance(self, content: Content, user_context: Dict[str, any]) -> float:
        """
        Calculate contextual relevance score (0-1) based on various factors
        """
        relevance_score = 0.0
        max_possible_score = sum(self.context_weights.values())
        
        # Time of day relevance
        if 'time_of_day' in user_context and content.timestamp:
            user_active_time = user_context['time_of_day']
            content_hour = content.timestamp.hour
            
            # Assuming users are more engaged during certain hours
            peak_hours = [7, 8, 9, 12, 13, 14, 18, 19, 20, 21, 22]
            if content_hour in peak_hours:
                relevance_score += self.context_weights['time_of_day']
        
        # Location relevance
        if 'user_location' in user_context:
            # This would check if content is relevant to user's location
            # For now, it's a simplified check
            user_location = user_context['user_location']
            # In a real system, this would require geolocation features in content
            relevance_score += self.context_weights['user_location'] * 0.5  # Assumed 50% match
        
        # Device type
        if 'device_type' in user_context:
            device_pref = user_context['device_type']
            # Different content types might be preferred on different devices
            relevance_score += self.context_weights['device_type']
        
        # Trending topics
        if 'trending_topics' in user_context and content.features:
            user_trends = user_context.get('trending_topics', [])
            content_topics = [k for k, v in content.features.items() if abs(v) > 0.5]
            matching_trends = set(user_trends) & set(content_topics)
            if matching_trends:
                relevance_score += self.context_weights['trending_topics']
        
        # Social context - who else is engaging with the content
        if content.engagement_stats:
            social_relevance = content.engagement_stats.get('social_relevance', 0)
            relevance_score += self.context_weights['social_context'] * social_relevance
        
        # Normalize to 0-1 range
        if max_possible_score > 0:
            return min(1.0, relevance_score / max_possible_score)
        return 0.0


class PersonalizationEngine:
    """Engine to adapt content ranking based on user behavior"""
    
    def __init__(self):
        self.user_profiles: Dict[str, UserProfile] = {}
        self.contextual_scorer = ContextualRelevanceScorer()
        self.feedback_processor = RealTimeFeedbackProcessor()
        
    def update_user_profile(self, user_id: str, content_id: str, 
                          interaction_type: str = "view", value: float = 1.0):
        """Update user profile based on interaction with content"""
        if user_id not in self.user_profiles:
            # Create a default profile if user doesn't exist
            self.user_profiles[user_id] = UserProfile(
                id=user_id,
                preferences={},
                engagement_history=[],
                topics_interest={},
                preferred_authors={}
            )
        
        profile = self.user_profiles[user_id]
        profile.engagement_history.append(content_id)
        
        # Note: In a real system, you'd have access to content features here
        # For now, we'll just record the interaction
    
    def record_real_time_feedback(self, content_id: str, feedback_type: str, 
                                 user_id: Optional[str] = None, feedback_value: float = 1.0):
        """
        Record and process real-time feedback to influence rankings
        """
        return self.feedback_processor.process_feedback(content_id, feedback_type, 
                                                       feedback_value, user_id)
    
    def adapt_signals_for_user(self, user_id: str, original_signals: Dict[str, float], 
                              adaptation_factor: float = 0.2) -> Dict[str, float]:
        """Adapt original signals based on user's behavior and preferences"""
        if user_id not in self.user_profiles:
            # If no profile exists for user, return original signals
            return original_signals
        
        profile = self.user_profiles[user_id]
        
        # Combine original signals with user preferences
        adapted_signals = original_signals.copy()
        
        # Boost topics the user has shown interest in
        for topic, interest_level in profile.topics_interest.items():
            if topic in adapted_signals:
                adapted_signals[topic] += interest_level * adaptation_factor
            else:
                adapted_signals[topic] = interest_level * adaptation_factor
        
        return adapted_signals


class RealTimeFeedbackProcessor:
    """Processes real-time user feedback to adjust rankings"""
    
    def __init__(self):
        self.feedback_buffer = {}  # Temporary storage for recent feedback
        self.feedback_weights = {
            'like': 0.1,
            'dislike': -0.15,
            'share': 0.2,
            'comment': 0.25,
            'view_duration': 0.05,  # Per second viewed
            'skip': -0.05,
            'block': -0.5,
            'report': -0.4
        }
    
    def process_feedback(self, content_id: str, feedback_type: str, 
                        feedback_value: float = 1.0, user_id: Optional[str] = None) -> Dict[str, float]:
        """
        Process real-time feedback and return signal adjustments
        """
        adjustment = {}
        
        if feedback_type in self.feedback_weights:
            weight = self.feedback_weights[feedback_type]
            adjustment = {content_id: weight * feedback_value}
        
        # Store feedback in buffer with timestamp
        if content_id not in self.feedback_buffer:
            self.feedback_buffer[content_id] = []
        
        self.feedback_buffer[content_id].append({
            'type': feedback_type,
            'value': feedback_value,
            'user_id': user_id,
            'timestamp': datetime.now()
        })
        
        # Clean up old feedback (older than 1 hour)
        self._cleanup_old_feedback()
        
        return adjustment
    
    def get_recent_feedback_impact(self, content_id: str) -> float:
        """
        Get the cumulative impact of recent feedback for a piece of content
        """
        if content_id not in self.feedback_buffer:
            return 0.0
        
        impact = 0.0
        for feedback in self.feedback_buffer[content_id]:
            feedback_type = feedback['type']
            if feedback_type in self.feedback_weights:
                impact += self.feedback_weights[feedback_type]
        
        return impact
    
    def _cleanup_old_feedback(self):
        """
        Remove feedback older than 1 hour
        """
        current_time = datetime.now()
        expired_content_ids = []
        
        for content_id, feedback_list in self.feedback_buffer.items():
            # Filter out feedback older than 1 hour
            recent_feedback = [
                fb for fb in feedback_list 
                if (current_time - fb['timestamp']).total_seconds() < 3600
            ]
            
            if not recent_feedback:
                expired_content_ids.append(content_id)
            else:
                self.feedback_buffer[content_id] = recent_feedback
        
        # Remove expired content entries
        for content_id in expired_content_ids:
            del self.feedback_buffer[content_id]


class ManipulationDetector:
    """Detects and mitigates potential manipulation attempts in content"""
    
    def __init__(self, suspicious_engagement_ratio: float = 5.0,
                 max_engagement_velocity: float = 10.0):
        """
        :param suspicious_engagement_ratio: Ratio above which engagement seems suspicious
        :param max_engagement_velocity: Max rate of engagement increase before suspicion
        """
        self.suspicious_engagement_ratio = suspicious_engagement_ratio
        self.max_engagement_velocity = max_engagement_velocity
    
    def detect_manipulation(self, content: Content) -> Tuple[bool, float, str]:
        """
        Detect if content shows signs of manipulation
        Returns (is_suspicious, penalty_factor, reason)
        """
        if not content.engagement_stats:
            return False, 0.0, "No engagement data available"
        
        # Check for unusually high engagement-to-view ratios
        likes = content.engagement_stats.get('likes', 0)
        shares = content.engagement_stats.get('shares', 0)
        comments = content.engagement_stats.get('comments', 0)
        views = content.engagement_stats.get('views', 1)  # Avoid division by zero
        
        total_engagement = likes + shares + comments
        engagement_ratio = total_engagement / views if views > 0 else 0
        
        # Check if engagement ratio is suspiciously high
        if engagement_ratio > self.suspicious_engagement_ratio:
            penalty = min(engagement_ratio / self.suspicious_engagement_ratio, 0.9)  # Max 90% penalty
            return True, penalty, f"suspicious engagement ratio: {engagement_ratio:.2f}"
        
        # Check for suspicious velocity (sudden spikes in engagement)
        if 'velocity' in content.engagement_stats:
            velocity = content.engagement_stats['velocity']
            if velocity > self.max_engagement_velocity:
                penalty = min(velocity / self.max_engagement_velocity * 0.5, 0.8)  # Up to 80% penalty
                return True, penalty, f"suspicious engagement velocity: {velocity:.2f}"
        
        return False, 0.0, "normal engagement pattern"


class BiasDetector:
    """Detects and mitigates potential bias in content ranking"""
    
    def __init__(self, protected_attributes: List[str] = None):
        """
        :param protected_attributes: List of content attributes that should be balanced
        e.g., ["author_gender", "author_ethnicity", "topic_category"]
        """
        self.protected_attributes = protected_attributes or ["author_id"]
    
    def detect_bias(self, ranked_contents: List[RatedContent]) -> Dict[str, float]:
        """
        Detect potential bias in ranked content based on protected attributes
        Returns a dictionary with bias scores for each attribute (higher = more biased)
        """
        bias_report = {}
        
        for attr in self.protected_attributes:
            # Count occurrences of each attribute value
            attr_counts = {}
            total_count = len(ranked_contents)
            
            for item in ranked_contents:
                attr_value = getattr(item.content, attr, None)
                if attr_value:
                    attr_counts[attr_value] = attr_counts.get(attr_value, 0) + 1
            
            # Calculate bias using entropy (lower entropy = higher bias)
            if total_count > 0:
                entropy = 0.0
                for count in attr_counts.values():
                    p = count / total_count
                    if p > 0:
                        entropy -= p * math.log2(p)
                
                # Normalize entropy to 0-1 range (0 = completely biased, 1 = perfectly balanced)
                max_entropy = math.log2(len(attr_counts)) if attr_counts else 1.0
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 1.0
                bias_report[attr] = 1 - normalized_entropy  # Higher score = more bias
        
        return bias_report
    
    def apply_bias_mitigation(self, ranked_contents: List[RatedContent], 
                            bias_threshold: float = 0.7) -> List[RatedContent]:
        """
        Apply bias mitigation techniques to reduce overrepresentation of certain groups
        """
        # For this implementation, we'll use a simple round-robin approach
        # to ensure more diverse content gets ranked higher
        if not ranked_contents:
            return ranked_contents
            
        # Group contents by author_id (simplified bias mitigation)
        grouped_contents = {}
        for item in ranked_contents:
            author_id = getattr(item.content, 'author_id', 'unknown')
            if author_id not in grouped_contents:
                grouped_contents[author_id] = []
            grouped_contents[author_id].append(item)
        
        # Create a more balanced ranking using round-robin selection
        balanced_ranking = []
        all_authors = list(grouped_contents.keys())
        
        max_items_per_author = max(len(items) for items in grouped_contents.values())
        
        for i in range(max_items_per_author):
            for author in all_authors:
                if i < len(grouped_contents[author]):
                    balanced_ranking.append(grouped_contents[author][i])
        
        return balanced_ranking


@dataclass
class Content:
    """Represents content with features and metadata"""
    id: str
    features: Dict[str, float]
    text: str
    timestamp: Optional[datetime] = None  # For time decay
    author_id: Optional[str] = None  # For author reputation and diversity
    engagement_stats: Optional[Dict[str, float]] = None  # Like, share, comment counts

@dataclass
class RatedContent:
    """Content with ranking score and explanation"""
    content: Content
    score: float
    explanation: str

class ContentRanker(ABC):
    """Abstract base class for ranking algorithms"""
    
    @abstractmethod
    def rank_contents(self, contents: List[Content]) -> List[RatedContent]:
        """Rank contents based on implementation-specific logic"""
        pass

class EngagementPredictor:
    """Predicts engagement probability for content"""
    
    def __init__(self):
        # In a real system, you'd train a model with historical data
        # For this implementation, we'll use a simplified approach
        self.manipulation_detector = ManipulationDetector()
    
    def predict_engagement(self, content: Content, user_signals: Dict[str, float]) -> float:
        """
        Predict engagement probability (0-1) based on content features and user signals
        This is a simplified model - in a real system you'd use ML models
        """
        # Base engagement score from feature matching
        base_score = 0.0
        if content.features:
            signal_keys = set(user_signals.keys()) & set(content.features.keys())
            base_score = sum(user_signals[key] * content.features[key] for key in signal_keys)
            
        # Normalize based on max possible score
        max_possible_score = sum(abs(v) for v in user_signals.values())
        if max_possible_score > 0:
            base_engagement = base_score / max_possible_score
        else:
            base_engagement = 0.0
        
        # Apply manipulation detection and penalties
        is_suspicious, penalty, reason = self.manipulation_detector.detect_manipulation(content)
        if is_suspicious:
            base_engagement = base_engagement * (1 - penalty)
        
        # Additional factors can be added here like:
        # - content length
        # - presence of media
        # - author reputation
        # - recency
        
        # Clamp between 0 and 1
        return max(0.0, min(1.0, base_engagement))

class SignalRanker(ContentRanker):
    """Signal-based ranking similar to original Gemini approach with enhancements"""
    
    def __init__(self, user_signals: Dict[str, float], 
                 time_decay_factor: float = 0.1,
                 engagement_weight: float = 0.3,
                 freshness_weight: float = 0.2,
                 contextual_weight: float = 0.15,
                 user_id: Optional[str] = None):
        if not user_signals:
            raise ValueError("user_signals cannot be empty")
        if not all(isinstance(v, (int, float)) for v in user_signals.values()):
            raise TypeError("All signal values must be numeric")
            
        self.user_signals = user_signals
        self.time_decay_factor = time_decay_factor  # Controls how fast content decays
        self.engagement_weight = engagement_weight
        self.freshness_weight = freshness_weight
        self.contextual_weight = contextual_weight  # Weight for contextual relevance
        self.engagement_predictor = EngagementPredictor()
        self.user_id = user_id
        self.personalization_engine = PersonalizationEngine()
        
    def rank_contents(self, contents: List[Content], user_id: Optional[str] = None, 
                     user_context: Optional[Dict[str, any]] = None,
                     include_real_time_feedback: bool = True) -> List[RatedContent]:
        if not contents:
            return []
            
        # Use user-specific signals if personalization is enabled
        current_signals = self.user_signals
        if user_id and self.personalization_engine:
            current_signals = self.personalization_engine.adapt_signals_for_user(
                user_id, self.user_signals
            )
        
        # Convert current_signals to numpy array for vectorized operations
        signal_keys = sorted(current_signals.keys())
        signal_values = np.array([current_signals[k] for k in signal_keys])
        
        ranked = []
        for content in contents:
            base_score = 0.0
            explanation_parts = []
            
            if not content.features:
                ranked.append(RatedContent(content, 0.0, "No features available"))
                continue
            
            # Calculate base signal matching score with personalized signals (vectorized)
            content_values = np.array([content.features.get(k, 0) for k in signal_keys])
            base_score = np.dot(signal_values, content_values)
            
            # Calculate engagement prediction score
            engagement_score = self.engagement_predictor.predict_engagement(content, current_signals)
            engagement_component = engagement_score * self.engagement_weight
            
            # Calculate freshness score if timestamp is available
            freshness_score = 0.0
            if content.timestamp:
                # Calculate age in hours
                age_hours = (datetime.now() - content.timestamp).total_seconds() / 3600
                # Time decay using exponential decay - more aggressive decay for older content
                freshness_score = math.exp(-self.time_decay_factor * age_hours)
                
                # Alternative: S-curve decay for more realistic social media behavior
                # This gives more weight to very recent content
                freshness_score_s_curve = 1 / (1 + math.exp(2 * (age_hours - 6)))  # 6 hours as inflection point
                freshness_score = freshness_score_s_curve
            else:
                # Content without timestamp gets minimum freshness score
                freshness_score = 0.0
            freshness_component = freshness_score * self.freshness_weight
            
            # Calculate contextual relevance score
            contextual_score = 0.0
            if user_context and self.personalization_engine:
                contextual_score = self.personalization_engine.contextual_scorer.calculate_contextual_relevance(
                    content, user_context
                )
            contextual_component = contextual_score * self.contextual_weight
            
            # Calculate real-time feedback impact
            feedback_impact = 0.0
            if include_real_time_feedback and self.personalization_engine:
                feedback_impact = self.personalization_engine.feedback_processor.get_recent_feedback_impact(
                    content.id
                )
            
            # Combine all components
            final_score = base_score + engagement_component + freshness_component + contextual_component + feedback_impact
            
            # Create explanation
            if signal_keys:
                # Use numpy to find the index of the max value
                max_idx = np.argmax(np.abs(signal_values * content_values))
                top_signal = signal_keys[max_idx]
                explanation_parts.append(f"high match on {top_signal}")
            if engagement_component > 0:
                explanation_parts.append(f"predicted engagement: {engagement_score:.2f}")
            if freshness_component > 0:
                explanation_parts.append(f"freshness factor: {freshness_score:.2f}")
            if contextual_component > 0:
                explanation_parts.append(f"contextual relevance: {contextual_score:.2f}")
            if abs(feedback_impact) > 0.001:  # Only add if feedback had meaningful impact
                explanation_parts.append(f"real-time feedback impact: {feedback_impact:.3f}")
            
            # Add personalization note if applicable
            if user_id and current_signals != self.user_signals:
                explanation_parts.append("personalized for user")
            
            explanation = f"Shown because {' and '.join(explanation_parts)}" if explanation_parts else "No matching signals found"
                
            ranked.append(RatedContent(content, final_score, explanation))
        
        return sorted(ranked, key=lambda x: x.score, reverse=True)

class HybridRanker(SignalRanker):
    """Grok-like hybrid ranking with prompt customization and additional features"""
    
    def __init__(self, user_signals: Dict[str, float], 
                 custom_prompt: str,
                 time_decay_factor: float = 0.1,
                 engagement_weight: float = 0.3,
                 freshness_weight: float = 0.2,
                 diversity_penalty: float = 0.1,
                 user_id: Optional[str] = None):
        super().__init__(user_signals, time_decay_factor, engagement_weight, freshness_weight, user_id)
        if not custom_prompt.strip():
            raise ValueError("Custom prompt cannot be empty")
            
        self.custom_prompt = custom_prompt.lower().split()
        self.prompt_cache = {}  # Simple content-based caching
        self.diversity_penalty = diversity_penalty  # Penalty for similar content
        
    def _calculate_prompt_match(self, content: Content) -> float:
        """Calculate prompt match score with caching"""
        content_text = content.text.lower()
        if content_text in self.prompt_cache:
            return self.prompt_cache[content_text]
            
        # Use TF-IDF-like approach for better matching
        content_words = re.findall(r'\b\w+\b', content_text)
        match_score = sum(1 for word in self.custom_prompt if word in content_words)
        
        # Normalize by content length to avoid bias toward longer content
        if len(content_words) > 0:
            match_score = match_score / len(content_words)
        else:
            match_score = 0.0
            
        self.prompt_cache[content_text] = match_score
        return match_score
        
    def _apply_diversity_penalty(self, ranked_contents: List[RatedContent], 
                                max_penalty: float = 0.5) -> List[RatedContent]:
        """
        Apply diversity penalty to reduce duplicate or very similar content
        This helps prevent filter bubbles and increases content variety
        """
        if not ranked_contents or len(ranked_contents) <= 1:
            return ranked_contents
            
        # Enhanced diversity algorithm with multiple factors
        authors_seen = set()
        topics_seen = set()
        content_types_seen = set()
        
        diversified = []
        
        for rated_content in ranked_contents:
            penalty = 0.0
            penalty_reasons = []
            
            # Check author diversity
            if rated_content.content.author_id and rated_content.content.author_id in authors_seen:
                penalty += self.diversity_penalty
                penalty_reasons.append(f"author {rated_content.content.author_id}")
            
            # Check content topic diversity based on features
            topic_key = self._extract_topic(rated_content.content)
            if topic_key and topic_key in topics_seen:
                penalty += self.diversity_penalty * 0.7  # Slightly less penalty for topics
                penalty_reasons.append(f"topic '{topic_key}'")
            
            # Check content type diversity based on features
            content_type = self._extract_content_type(rated_content.content)
            if content_type and content_type in content_types_seen:
                penalty += self.diversity_penalty * 0.5  # Less penalty for content type
                penalty_reasons.append(f"content type '{content_type}'")
            
            # Apply penalty
            if penalty > 0:
                penalty = min(penalty, max_penalty)  # Cap the penalty
                new_score = max(0, rated_content.score * (1 - penalty))
                
                explanation = f"{rated_content.explanation} with diversity penalty for {' and '.join(penalty_reasons)}"
                diversified.append(RatedContent(
                    rated_content.content, 
                    new_score, 
                    explanation
                ))
                
                # Only add to seen sets if penalty was applied
                # This allows some duplicates but prevents complete filter bubbles
                if rated_content.content.author_id:
                    authors_seen.add(rated_content.content.author_id)
                if topic_key:
                    topics_seen.add(topic_key)
                if content_type:
                    content_types_seen.add(content_type)
            else:
                diversified.append(rated_content)
                if rated_content.content.author_id:
                    authors_seen.add(rated_content.content.author_id)
                if topic_key:
                    topics_seen.add(topic_key)
                if content_type:
                    content_types_seen.add(content_type)
        
        # Re-sort after applying penalties
        return sorted(diversified, key=lambda x: x.score, reverse=True)
    
    def _extract_topic(self, content: Content) -> str:
        """Extract topic from content features"""
        if content.features:
            # Find the most significant feature as the topic
            if content.features:
                dominant_feature = max(content.features.keys(), key=lambda k: abs(content.features[k]))
                return dominant_feature
        return "general"
    
    def _extract_content_type(self, content: Content) -> str:
        """Extract content type based on features"""
        if content.features:
            # Look for content type indicators in features
            for feature in content.features:
                if "type" in feature.lower():
                    return content.features[feature]
        return "text"
    
    def rank_contents(self, contents: List[Content], user_id: Optional[str] = None, 
                     user_context: Optional[Dict[str, any]] = None,
                     include_real_time_feedback: bool = True) -> List[RatedContent]:
        ranked = []
        for content in contents:
            # Get base signal score with engagement, freshness, contextual relevance and feedback
            base_rated = super().rank_contents([content], user_id, user_context, include_real_time_feedback)[0]
            
            # Calculate prompt enhancement
            prompt_score = self._calculate_prompt_match(content)
            # Scale prompt score to not dominate the base score
            prompt_enhancement = prompt_score * 0.5  # Weight for prompt matching
            
            total_score = base_rated.score + prompt_enhancement
            
            # Update explanation to include prompt matching
            explanation = (f"{base_rated.explanation} and "
                          f"enhanced by prompt '{' '.join(self.custom_prompt[:5])}...' match")
            
            ranked.append(RatedContent(content, total_score, explanation))
        
        # Apply diversity penalty after initial ranking
        diversified_ranked = self._apply_diversity_penalty(ranked)
        
        # Sort again after diversity adjustments
        return sorted(diversified_ranked, key=lambda x: x.score, reverse=True)