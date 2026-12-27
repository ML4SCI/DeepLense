import numpy as np 
import pandas as pd 
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms.functional as F
from typing import Tuple, Union, List, Optional
import time
import timm

try:
    from .ChangedPhysicsInformedEncoder import ChangedPhysicsInformedEncoder
    from .FeedForwardBlock import FeedForwardBlock
    from .Flatten import Flatten
    from .ShiftPatchTokenizer import ShiftPatchTokenizer
    from .TransformerLSABlock import TransformerLSABlock
except ImportError:
    from ChangedPhysicsInformedEncoder import ChangedPhysicsInformedEncoder
    from FeedForwardBlock import FeedForwardBlock
    from Flatten import Flatten
    from ShiftPatchTokenizer import ShiftPatchTokenizer
    from TransformerLSABlock import TransformerLSABlock

class Decoder(nn.Module):
    def __init__(self,
                 image_size: int,
                 patch_size: int,
                 embed_dim: int,
                 in_channels: int,
                 num_classes: int,
                 num_heads: int,
                 num_hidden_neurons: int,
                 num_hidden_layers: int,
                 transformer_activation: nn.Module,
                 feedforward_activation: nn.Module,
                 num_transformer_blocks: int,
                 mode:str,
                 device: torch.device,
                 dropout_rate: float = 0.1,
                 pretrained: bool = True):
        """
        Initializes Lensformer, a Relativistic Physics-Informed Vision Transformer (PIViT) Architecture for Dark Matter Morphology.

        Args:
            image_size (int): Size of the input image (assumed square).
            patch_size (int): Size of each image patch (assumed square).
            embed_dim (int): Dimension of the embedding space.
            in_channels (int): Number of input channels.
            num_classes (int): Number of target classes.
            num_heads (int): Number of attention heads.
            num_hidden_neurons (int): Number of neurons in hidden layers.
            num_hidden_layers (int): Number of hidden layers.
            transformer_activation (nn.Module): Activation function for transformer blocks.
            feedforward_activation (nn.Module): Activation function for feedforward layers.
            num_transformer_blocks (int): Number of transformer blocks.
            device (torch.device): Computational device (CPU/GPU).
            dropout_rate (float, optional): Dropout rate. Defaults to 0.1.
        """
        super(Decoder, self).__init__()

        # Initialize parameters
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.num_hidden_neurons = num_hidden_neurons
        self.num_hidden_layers = num_hidden_layers
        self.transformer_activation = transformer_activation
        self.feedforward_activation = feedforward_activation
        self.num_transformer_blocks = num_transformer_blocks
        self.device = device
        self.dropout_rate = dropout_rate

        # Initialize modules
        self.initial_tokenizer = ShiftPatchTokenizer(image_size=image_size, embedding_size=embed_dim, patch_size=patch_size, num_channels=in_channels, translation_mode="diagonal", device=device)
        """self.secondary_tokenizer = ShiftPatchTokenizer(image_size=image_size, embedding_size=embed_dim, patch_size=patch_size, num_channels=in_channels, translation_mode="diagonal", device=device)
        self.tertiary_tokenizer = ShiftPatchTokenizer(image_size=image_size, embedding_size=embed_dim, patch_size=patch_size, num_channels=in_channels, translation_mode="diagonal", device=device)"""
        self.encoder = ChangedPhysicsInformedEncoder(image_size=image_size, 
                                              patch_size=patch_size, 
                                              embedding_dim = embed_dim, 
                                              num_patches = self.initial_tokenizer.get_num_patches(), 
                                              num_heads=num_heads,
                                              hidden_dim=num_hidden_neurons, 
                                              transformer_block_activation_function=feedforward_activation, 
                                              num_transformer_block = num_transformer_blocks,
                                              device = device, 
                                              k_max = 1.2, 
                                              k_min = 0.8)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerLSABlock(embedding_dim = embed_dim,
                                num_head = num_heads,
                                num_patches = self.initial_tokenizer.get_num_patches(),
                                num_hidden_neurons=num_hidden_neurons,
                                num_hidden_layers=1,
                                activation_function=transformer_activation,
                                device=device)
            for _ in range(num_transformer_blocks)
        ])

        # Flatten and FeedForward layers
        self.flatten_layer = Flatten((self.initial_tokenizer.get_num_patches() + 1) * embed_dim)
        if mode=="large":
            self.decoder1 = timm.create_model("efficientnet_b0", pretrained=pretrained)
            self.decoder1.conv_stem = nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
            self.decoder2 = timm.create_model("efficientnet_b0", pretrained=pretrained)
            self.decoder2.conv_stem = nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        elif mode=="small":
            self.decoder1 = timm.create_model("mobilenetv3_small_050", pretrained=pretrained)
            self.decoder1.conv_stem = nn.Conv2d(1, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
            self.decoder2 = timm.create_model("mobilenetv3_small_050", pretrained=pretrained)
            self.decoder2.conv_stem = nn.Conv2d(1, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        else:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'large' or 'small'.")
        
        self.fc = FeedForwardBlock(in_dim = 1000*2,
                                                  out_dim = num_classes,
                                                  hidden_dim = num_hidden_neurons,
                                                  num_hidden_layers = num_hidden_layers,
                                                  activation_function = feedforward_activation,
                                                  task_type = 'multiclass',
                                                  dropout=dropout_rate)
        #self.fc = nn.Linear(1000*2,num_classes)
        
    def invert_lens(self, images: torch.Tensor, distortions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = images.size(0)
        images_T = images.reshape(batch_size, 1, self.image_size, self.image_size)
        if distortions is None:
            distortions = torch.ones_like(images_T)
        else:
            distortions = distortions.reshape(batch_size, 1, self.image_size, self.image_size)
        # Tokenize input images into patches
        initial_patches = self.initial_tokenizer(images_T)

        # Encode images and patches
        lens_corrected_images = self.encoder(images_T, initial_patches, distortions)

        return lens_corrected_images

    def forward(self, images: torch.Tensor,distortions) -> torch.Tensor:
        """
        Forward pass through the Physics-Informed Vision Transformer.

        Args:
            images (Tensor): Input images with shape (batch_size, channels, height, width).

        Returns:
            Tensor: Model predictions with shape (batch_size, num_classes).
        """
        target_device = self.initial_tokenizer.class_embedding.device
        images = images.to(target_device)
        distortions = distortions.to(target_device)
        batch_size = images.size(0)
        distortions = distortions.view(batch_size,1,self.image_size,self.image_size)

        # Tokenize input images into patches
        initial_patches = self.initial_tokenizer(images.reshape(batch_size, 1, self.image_size, self.image_size))
        
        info,lens_corrected_images = self.encoder(images, initial_patches,distortions)
        source = lens_corrected_images.view(batch_size, 1, self.image_size, self.image_size)
        source = source.to(target_device)
        
        image_feats = self.decoder1(images)
        source_feats = self.decoder1(source)
        dis_feats = self.decoder2(distortions)
        
        # Pass through transformer blocks
        verbose = 2
        if verbose ==0:
            print("source_shape = ",source_patches.shape)
            print("observed_shape = ",initial_patches.shape)
            print("distortion_shape = ",dis_patches.shape)
            print("concat feats",concatenated.shape)

        """for block in self.transformer_blocks:
            dis_feats = block(key = dis_patches,value = dis_patches)
        #concatenated = torch.concat((dis_patches,source_feats,initial_patches),dim=2)
        # Flatten the patches"""
        concatenated = torch.concat((image_feats-source_feats,dis_feats),dim=1)
        #flattened_patches = self.flatten_layer(dis_feats)
        # Generate final predictions
        final_predictions = self.fc(concatenated)
        return info,source,final_predictions
