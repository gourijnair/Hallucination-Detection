"""
gradcam/gradcam.py — Grad-CAM implementation for SimpleCNN

Targets the last Conv2d layer, registers hooks to capture gradients and
feature maps, and produces a normalized heatmap + visual overlay.
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Grad-CAM for a PyTorch model.

    Usage:
        cam = GradCAM(model, target_layer=model.block3[0])
        heatmap = cam.generate(input_tensor, class_idx)
        overlay  = cam.overlay(heatmap, original_image_rgb)
        cam.remove_hooks()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._hooks: list = []
        self._register_hooks()

    # ── Hook registration ────────────────────────────────────────────────
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(forward_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook)
        )

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Heatmap generation ───────────────────────────────────────────────
    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> np.ndarray:
        """
        Args:
            input_tensor: shape (1, C, H, W), already on the model's device
            class_idx:    target class index; if None uses argmax of logits
        Returns:
            heatmap: float32 ndarray of shape (H, W), values in [0, 1]
        """
        self.model.eval()
        self.gradients = None
        self.activations = None

        output = self.model(input_tensor)           # forward
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Zero grads, then backward w.r.t. target class score
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=False)

        # GAP over spatial dims  → channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of feature maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Resize to input spatial size
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()          # (H, W)

        # Normalize 0-1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    # ── Visualization ────────────────────────────────────────────────────
    @staticmethod
    def overlay(
        heatmap: np.ndarray,
        image_rgb: np.ndarray,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """
        Overlay a Grad-CAM heatmap on a uint8 RGB image.

        Args:
            heatmap:   float32 (H, W) in [0, 1]
            image_rgb: uint8  (H, W, 3) RGB
            alpha:     opacity of the heatmap layer
        Returns:
            blended: uint8 (H, W, 3) RGB
        """
        h, w = image_rgb.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8   = (heatmap_resized * 255).astype(np.uint8)
        colormap        = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colormap_rgb    = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

        blended = (alpha * colormap_rgb + (1.0 - alpha) * image_rgb).astype(np.uint8)
        return blended

    # ── Convenience: get confidence and predicted class ──────────────────
    @torch.no_grad()
    def predict(self, input_tensor: torch.Tensor):
        """Returns (predicted_class_idx, confidence_float)."""
        self.model.eval()
        logits = self.model(input_tensor)
        probs  = torch.softmax(logits, dim=1)
        conf, cls = probs.max(dim=1)
        return cls.item(), conf.item()


class ViTGradCAM:
    """
    Grad-CAM adaptation for Vision Transformers.
    Extracts gradients from the 1D sequence, drops the CLS token, reshapes spatial patches,
    and produces a Grad-CAM heatmap.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None
        self._hooks: list = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
            if output.requires_grad:
                def backward_hook(grad):
                    self.gradients = grad.detach()
                    
                handle = output.register_hook(backward_hook)
                self._hooks.append(handle)

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        self.gradients = None
        self.activations = None

        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=False)

        # Drop CLS token (index 0)
        grads = self.gradients[:, 1:, :]  # (1, 64, 128)
        acts = self.activations[:, 1:, :] # (1, 64, 128)

        # Reshape to (1, 128, 8, 8) since 64 patches = 8x8
        B, N, C = grads.shape
        H_patch = int(np.sqrt(N))
        W_patch = H_patch
        grads = grads.transpose(1, 2).reshape(B, C, H_patch, W_patch)
        acts = acts.transpose(1, 2).reshape(B, C, H_patch, W_patch)

        # GAP over spatial dims -> channel weights
        weights = grads.mean(dim=(2, 3), keepdim=True) # (1, 128, 1, 1)

        # Weighted combination
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Resize to input spatial size
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    @staticmethod
    def overlay(heatmap: np.ndarray, image_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        return GradCAM.overlay(heatmap, image_rgb, alpha)

    @torch.no_grad()
    def predict(self, input_tensor: torch.Tensor):
        self.model.eval()
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        conf, cls = probs.max(dim=1)
        return cls.item(), conf.item()
