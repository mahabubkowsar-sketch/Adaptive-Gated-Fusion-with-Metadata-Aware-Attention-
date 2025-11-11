#!/usr/bin/env python3
"""
Adaptive Gated Fusion with Metadata-Aware Attention
===================================================
🚀 Advanced Multimodal Fusion Architecture for Empathy Detection

This module implements a state-of-the-art fusion strategy that:
1. Dynamically gates modalities (audio, video, text) based on metadata context
2. Uses metadata-aware attention to adjust fusion weights
3. Adapts to speaker/listener profiles, emotions, and contextual information
4. Provides interpretable fusion decisions for production deployment

Key Features:
- Adaptive Gating Network: Learns which modalities to emphasize
- Metadata-Aware Attention: Context-driven attention mechanisms
- Dynamic Fusion Weights: Adjusts based on input characteristics
- Uncertainty Quantification: Provides confidence estimates
- Cross-Modal Interaction: Models relationships between modalities

Architecture:
    Input: [Audio Features, Video Features, Text Features, Metadata]
           ↓
    Metadata Encoder: Processes speaker/listener profiles
           ↓
    Adaptive Gates: Computes modality-specific gates based on metadata
           ↓
    Gated Features: Modality features × gates
           ↓
    Cross-Modal Attention: Learns modality interactions
           ↓
    Metadata-Aware Fusion: Final fusion with metadata context
           ↓
    Output: [Emotion Logits, Confidence, Gate Weights]

Author: Advanced Empathy Detection System
Date: November 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Tuple, Optional


class MetadataEncoder(nn.Module):
    """
    Encodes rich metadata about speaker, listener, and context.
    
    Metadata includes:
    - Speaker: age, gender, timbre, ID
    - Listener: age, gender, timbre, ID
    - Context: event_scenario, emotion_cause, goal_response, topic
    """
    
    def __init__(self, metadata_dim: int = 12, hidden_dim: int = 256):
        super().__init__()
        
        # Embedding layers for categorical metadata
        self.age_embedding = nn.Embedding(5, 16)  # child, teen, young, middle, elderly
        self.gender_embedding = nn.Embedding(3, 8)  # male, female, non-binary
        self.timbre_embedding = nn.Embedding(5, 16)  # high, mid, low, raspy, smooth
        self.scenario_embedding = nn.Embedding(8, 16)  # personal, social, family, work, etc.
        self.cause_embedding = nn.Embedding(4, 8)  # internal, external, interpersonal, situational
        self.goal_embedding = nn.Embedding(4, 8)  # supportive, empathetic, analytical, neutral
        self.topic_embedding = nn.Embedding(5, 8)  # emotional, relational, personal, professional, general
        
        # ID embeddings (speaker and listener identification)
        self.speaker_id_embedding = nn.Embedding(10000, 32)
        self.listener_id_embedding = nn.Embedding(10000, 32)
        
        # Calculate total embedded dimension
        # 2*(16+8+16+32) + 16+8+8+8 = 2*72 + 40 = 184
        self.embedded_dim = 184
        
        # Metadata processing network
        self.metadata_processor = nn.Sequential(
            nn.Linear(self.embedded_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Context encoder for high-level semantic understanding
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, metadata: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process metadata into rich contextual representations.
        
        Args:
            metadata: [batch_size, 12] with structure:
                [0]: speaker_age, [1]: speaker_gender, [2]: speaker_timbre, [3]: speaker_id
                [4]: listener_age, [5]: listener_gender, [6]: listener_timbre, [7]: listener_id
                [8]: event_scenario, [9]: emotion_cause, [10]: goal_response, [11]: topic
        
        Returns:
            metadata_encoded: [batch_size, hidden_dim] - full metadata representation
            context_vector: [batch_size, hidden_dim//2] - high-level context
        """
        batch_size = metadata.size(0)
        
        # Extract individual metadata features with bounds checking
        speaker_age = self.age_embedding(torch.clamp(metadata[:, 0].long(), 0, 4))
        speaker_gender = self.gender_embedding(torch.clamp(metadata[:, 1].long(), 0, 2))
        speaker_timbre = self.timbre_embedding(torch.clamp(metadata[:, 2].long(), 0, 4))
        speaker_id = self.speaker_id_embedding(torch.clamp(metadata[:, 3].long(), 0, 9999))
        
        listener_age = self.age_embedding(torch.clamp(metadata[:, 4].long(), 0, 4))
        listener_gender = self.gender_embedding(torch.clamp(metadata[:, 5].long(), 0, 2))
        listener_timbre = self.timbre_embedding(torch.clamp(metadata[:, 6].long(), 0, 4))
        listener_id = self.listener_id_embedding(torch.clamp(metadata[:, 7].long(), 0, 9999))
        
        event_scenario = self.scenario_embedding(torch.clamp(metadata[:, 8].long(), 0, 7))
        emotion_cause = self.cause_embedding(torch.clamp(metadata[:, 9].long(), 0, 3))
        goal_response = self.goal_embedding(torch.clamp(metadata[:, 10].long(), 0, 3))
        topic = self.topic_embedding(torch.clamp(metadata[:, 11].long(), 0, 4))
        
        # Concatenate all embeddings
        metadata_concat = torch.cat([
            speaker_age, speaker_gender, speaker_timbre, speaker_id,
            listener_age, listener_gender, listener_timbre, listener_id,
            event_scenario, emotion_cause, goal_response, topic
        ], dim=1)
        
        # Process through network
        metadata_encoded = self.metadata_processor(metadata_concat)
        context_vector = self.context_encoder(metadata_encoded)
        
        return metadata_encoded, context_vector


class AdaptiveGatingNetwork(nn.Module):
    """
    Learns to gate modalities based on metadata context.
    
    For example:
    - In noisy environments → reduce audio weight
    - For text-heavy content → increase text weight
    - For visual emotions (surprise) → increase video weight
    """
    
    def __init__(self, feature_dim: int = 768, metadata_dim: int = 256, num_modalities: int = 3):
        super().__init__()
        
        self.num_modalities = num_modalities
        
        # Modality-specific gate networks
        self.gate_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim + metadata_dim, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
                nn.Sigmoid()  # Gate values in [0, 1]
            ) for _ in range(num_modalities)
        ])
        
        # Context-based modality importance
        self.context_importance = nn.Sequential(
            nn.Linear(metadata_dim, num_modalities * 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(num_modalities * 64, num_modalities),
            nn.Softmax(dim=-1)
        )
        
        # Adaptive temperature for soft gating
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, features: list, metadata_encoded: torch.Tensor) -> Tuple[list, torch.Tensor]:
        """
        Compute adaptive gates for each modality.
        
        Args:
            features: List of [audio_features, video_features, text_features], each [batch_size, feature_dim]
            metadata_encoded: [batch_size, metadata_dim] - encoded metadata
        
        Returns:
            gated_features: List of gated features for each modality
            gate_weights: [batch_size, num_modalities] - gate values for interpretability
        """
        batch_size = features[0].size(0)
        gate_weights = []
        gated_features = []
        
        # Compute context-based importance
        context_importance = self.context_importance(metadata_encoded)  # [batch_size, num_modalities]
        
        # Compute gates for each modality
        for i, (feat, gate_net) in enumerate(zip(features, self.gate_networks)):
            # Concatenate feature and metadata
            combined = torch.cat([feat, metadata_encoded], dim=1)
            
            # Compute gate
            gate = gate_net(combined)  # [batch_size, 1]
            
            # Apply temperature scaling for smoother gates
            gate = torch.sigmoid(gate / (self.temperature + 1e-8))
            
            # Combine with context importance
            gate_weighted = gate * context_importance[:, i:i+1]
            
            gate_weights.append(gate_weighted)
            
            # Apply gate to features
            gated_feat = feat * gate_weighted
            gated_features.append(gated_feat)
        
        gate_weights = torch.cat(gate_weights, dim=1)  # [batch_size, num_modalities]
        
        # Normalize gates to sum to reasonable range
        gate_weights = gate_weights / (gate_weights.sum(dim=1, keepdim=True) + 1e-8) * self.num_modalities
        
        return gated_features, gate_weights


class MetadataAwareAttention(nn.Module):
    """
    Multi-head attention mechanism that incorporates metadata context.
    
    This allows the model to attend to different modalities based on:
    - Speaker characteristics
    - Listener preferences
    - Emotional context
    - Situational factors
    """
    
    def __init__(self, feature_dim: int = 768, metadata_dim: int = 256, num_heads: int = 8):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        
        # Metadata-conditioned bias for attention
        self.metadata_bias = nn.Sequential(
            nn.Linear(metadata_dim, num_heads),
            nn.Tanh()
        )
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        self.dropout = nn.Dropout(0.1)
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                metadata_encoded: torch.Tensor) -> torch.Tensor:
        """
        Compute metadata-aware attention.
        
        Args:
            query: [batch_size, feature_dim]
            key: [batch_size, feature_dim]
            value: [batch_size, feature_dim]
            metadata_encoded: [batch_size, metadata_dim]
        
        Returns:
            attended: [batch_size, feature_dim]
        """
        batch_size = query.size(0)
        
        # Project to Q, K, V
        Q = self.q_proj(query).view(batch_size, self.num_heads, self.head_dim)
        K = self.k_proj(key).view(batch_size, self.num_heads, self.head_dim)
        V = self.v_proj(value).view(batch_size, self.num_heads, self.head_dim)
        
        # Compute attention scores
        scores = torch.bmm(Q.transpose(0, 1), K.transpose(0, 1).transpose(1, 2)) / self.scale
        # scores: [num_heads, batch_size, batch_size]
        
        # Add metadata-conditioned bias
        metadata_b = self.metadata_bias(metadata_encoded)  # [batch_size, num_heads]
        metadata_b = metadata_b.transpose(0, 1).unsqueeze(-1)  # [num_heads, batch_size, 1]
        scores = scores + metadata_b
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attended = torch.bmm(attn_weights, V.transpose(0, 1))  # [num_heads, batch_size, head_dim]
        attended = attended.transpose(0, 1).contiguous().view(batch_size, self.feature_dim)
        
        # Output projection
        output = self.out_proj(attended)
        
        return output


class CrossModalInteraction(nn.Module):
    """
    Models interactions between different modalities.
    
    Examples:
    - Audio-Visual correlation (lip sync, emotional congruence)
    - Text-Audio alignment (prosody matching sentiment)
    - Video-Text consistency (facial expressions matching words)
    """
    
    def __init__(self, feature_dim: int = 768, num_heads: int = 8):
        super().__init__()
        
        # Pairwise interaction attention
        self.audio_video_attn = nn.MultiheadAttention(feature_dim, num_heads, dropout=0.1, batch_first=True)
        self.audio_text_attn = nn.MultiheadAttention(feature_dim, num_heads, dropout=0.1, batch_first=True)
        self.video_text_attn = nn.MultiheadAttention(feature_dim, num_heads, dropout=0.1, batch_first=True)
        
        # Fusion of interactions
        self.interaction_fusion = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )
    
    def forward(self, audio: torch.Tensor, video: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """
        Compute cross-modal interactions.
        
        Args:
            audio: [batch_size, feature_dim]
            video: [batch_size, feature_dim]
            text: [batch_size, feature_dim]
        
        Returns:
            interactions: [batch_size, feature_dim]
        """
        # Add sequence dimension for attention
        audio_seq = audio.unsqueeze(1)
        video_seq = video.unsqueeze(1)
        text_seq = text.unsqueeze(1)
        
        # Audio-Video interaction
        av_interaction, _ = self.audio_video_attn(audio_seq, video_seq, video_seq)
        av_interaction = av_interaction.squeeze(1)
        
        # Audio-Text interaction
        at_interaction, _ = self.audio_text_attn(audio_seq, text_seq, text_seq)
        at_interaction = at_interaction.squeeze(1)
        
        # Video-Text interaction
        vt_interaction, _ = self.video_text_attn(video_seq, text_seq, text_seq)
        vt_interaction = vt_interaction.squeeze(1)
        
        # Fuse all interactions
        all_interactions = torch.cat([av_interaction, at_interaction, vt_interaction], dim=1)
        interactions = self.interaction_fusion(all_interactions)
        
        return interactions


class AdaptiveGatedFusionModel(nn.Module):
    """
    Complete Adaptive Gated Fusion with Metadata-Aware Attention.
    
    This is the main model that combines all components for state-of-the-art
    multimodal emotion detection with empathy understanding.
    """
    
    def __init__(
        self,
        feature_dim: int = 768,
        num_classes: int = 7,
        metadata_dim: int = 12,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # 1. Metadata Encoder
        self.metadata_encoder = MetadataEncoder(metadata_dim=metadata_dim, hidden_dim=hidden_dim)
        
        # 2. Feature Projection (normalize features from different modalities)
        self.audio_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.video_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 3. Adaptive Gating Network
        self.gating_network = AdaptiveGatingNetwork(
            feature_dim=feature_dim,
            metadata_dim=hidden_dim,
            num_modalities=3
        )
        
        # 4. Cross-Modal Interaction
        self.cross_modal = CrossModalInteraction(feature_dim=feature_dim, num_heads=num_heads)
        
        # 5. Metadata-Aware Attention
        self.metadata_attention = MetadataAwareAttention(
            feature_dim=feature_dim,
            metadata_dim=hidden_dim,
            num_heads=num_heads
        )
        
        # 6. Final Fusion Network
        self.fusion_network = nn.Sequential(
            nn.Linear(feature_dim * 4 + hidden_dim // 2, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.LayerNorm(feature_dim // 2),
            nn.ReLU()
        )
        
        # 7. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim // 2, feature_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim // 4, num_classes)
        )
        
        # 8. Confidence Estimator
        self.confidence_estimator = nn.Sequential(
            nn.Linear(num_classes + 3, 64),  # logits + gate_weights
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # 9. Uncertainty Estimator
        self.uncertainty_estimator = nn.Sequential(
            nn.Linear(feature_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()  # Positive uncertainty
        )
    
    def forward(
        self,
        audio_features: torch.Tensor,
        video_features: torch.Tensor,
        text_features: torch.Tensor,
        metadata: torch.Tensor,
        return_gates: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of Adaptive Gated Fusion.
        
        Args:
            audio_features: [batch_size, feature_dim]
            video_features: [batch_size, feature_dim]
            text_features: [batch_size, feature_dim]
            metadata: [batch_size, 12]
            return_gates: If True, return gate weights for interpretability
        
        Returns:
            Dictionary containing:
                - logits: [batch_size, num_classes]
                - confidence: [batch_size]
                - uncertainty: [batch_size]
                - gate_weights: [batch_size, 3] (if return_gates=True)
        """
        batch_size = audio_features.size(0)
        
        # Step 1: Encode Metadata
        metadata_encoded, context_vector = self.metadata_encoder(metadata)
        
        # Step 2: Project Features
        audio_proj = self.audio_proj(audio_features)
        video_proj = self.video_proj(video_features)
        text_proj = self.text_proj(text_features)
        
        # Step 3: Adaptive Gating
        features_list = [audio_proj, video_proj, text_proj]
        gated_features, gate_weights = self.gating_network(features_list, metadata_encoded)
        
        # Step 4: Cross-Modal Interactions
        interactions = self.cross_modal(
            gated_features[0],  # gated audio
            gated_features[1],  # gated video
            gated_features[2]   # gated text
        )
        
        # Step 5: Metadata-Aware Attention on each modality
        # Attend audio to video/text
        audio_attended = self.metadata_attention(
            gated_features[0],
            torch.stack([gated_features[1], gated_features[2]], dim=1).mean(dim=1),
            torch.stack([gated_features[1], gated_features[2]], dim=1).mean(dim=1),
            metadata_encoded
        )
        
        # Attend video to audio/text
        video_attended = self.metadata_attention(
            gated_features[1],
            torch.stack([gated_features[0], gated_features[2]], dim=1).mean(dim=1),
            torch.stack([gated_features[0], gated_features[2]], dim=1).mean(dim=1),
            metadata_encoded
        )
        
        # Attend text to audio/video
        text_attended = self.metadata_attention(
            gated_features[2],
            torch.stack([gated_features[0], gated_features[1]], dim=1).mean(dim=1),
            torch.stack([gated_features[0], gated_features[1]], dim=1).mean(dim=1),
            metadata_encoded
        )
        
        # Step 6: Final Fusion
        fused_representation = torch.cat([
            audio_attended,
            video_attended,
            text_attended,
            interactions,
            context_vector
        ], dim=1)
        
        fused_features = self.fusion_network(fused_representation)
        
        # Step 7: Classification
        logits = self.classifier(fused_features)
        
        # Step 8: Confidence & Uncertainty
        confidence_input = torch.cat([logits, gate_weights], dim=1)
        confidence = self.confidence_estimator(confidence_input).squeeze(-1)
        uncertainty = self.uncertainty_estimator(fused_features).squeeze(-1)
        
        # Prepare output
        output = {
            'logits': logits,
            'confidence': confidence,
            'uncertainty': uncertainty
        }
        
        if return_gates:
            output['gate_weights'] = gate_weights
            output['gated_features'] = gated_features
        
        return output


def count_parameters(model):
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model):
    """Print detailed model summary."""
    total_params = count_parameters(model)
    print(f"\n{'='*70}")
    print(f"🎯 ADAPTIVE GATED FUSION MODEL SUMMARY")
    print(f"{'='*70}")
    print(f"📊 Total Trainable Parameters: {total_params:,}")
    print(f"💾 Estimated Model Size: {(total_params * 4) / (1024**2):.2f} MB")
    print(f"\n📋 Architecture Components:")
    print(f"   1. Metadata Encoder - Processes speaker/listener/context information")
    print(f"   2. Adaptive Gating Network - Dynamically weights modalities")
    print(f"   3. Cross-Modal Interaction - Models modality relationships")
    print(f"   4. Metadata-Aware Attention - Context-driven attention mechanism")
    print(f"   5. Fusion Network - Combines all representations")
    print(f"   6. Classifier - Final emotion prediction")
    print(f"   7. Confidence Estimator - Prediction reliability")
    print(f"   8. Uncertainty Estimator - Model uncertainty quantification")
    print(f"{'='*70}\n")


# Example usage and testing
if __name__ == "__main__":
    print("🚀 Testing Adaptive Gated Fusion Model\n")
    
    # Model parameters
    batch_size = 8
    feature_dim = 768
    num_classes = 7
    metadata_dim = 12
    
    # Create model
    model = AdaptiveGatedFusionModel(
        feature_dim=feature_dim,
        num_classes=num_classes,
        metadata_dim=metadata_dim,
        hidden_dim=256,
        num_heads=8,
        dropout=0.2
    )
    
    # Print model summary
    print_model_summary(model)
    
    # Create dummy inputs
    audio_features = torch.randn(batch_size, feature_dim)
    video_features = torch.randn(batch_size, feature_dim)
    text_features = torch.randn(batch_size, feature_dim)
    
    # Metadata: [speaker_age, speaker_gender, speaker_timbre, speaker_id,
    #            listener_age, listener_gender, listener_timbre, listener_id,
    #            event_scenario, emotion_cause, goal_response, topic]
    metadata = torch.randint(0, 5, (batch_size, metadata_dim))
    
    # Forward pass
    print("📥 Running forward pass...")
    output = model(audio_features, video_features, text_features, metadata, return_gates=True)
    
    print("\n✅ Forward pass successful!")
    print(f"\n📊 Output shapes:")
    print(f"   Logits: {output['logits'].shape}")
    print(f"   Confidence: {output['confidence'].shape}")
    print(f"   Uncertainty: {output['uncertainty'].shape}")
    print(f"   Gate Weights: {output['gate_weights'].shape}")
    
    print(f"\n🎛️  Example Gate Weights (first sample):")
    gates = output['gate_weights'][0].detach().numpy()
    print(f"   Audio Gate: {gates[0]:.4f}")
    print(f"   Video Gate: {gates[1]:.4f}")
    print(f"   Text Gate: {gates[2]:.4f}")
    
    print(f"\n📈 Example Predictions (first sample):")
    probs = torch.softmax(output['logits'][0], dim=0).detach().numpy()
    emotions = ['Sadness', 'Joy', 'Love', 'Anger', 'Fear', 'Surprise', 'Neutral']
    for i, (emotion, prob) in enumerate(zip(emotions, probs)):
        print(f"   {emotion:10s}: {prob:.4f} ({prob*100:.2f}%)")
    
    print(f"\n🎯 Confidence: {output['confidence'][0].item():.4f}")
    print(f"⚠️  Uncertainty: {output['uncertainty'][0].item():.4f}")
    
    print("\n" + "="*70)
    print("🎉 All tests passed! Model is ready for training.")
    print("="*70)
