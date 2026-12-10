"""CLIP candidate ranking (paper Sec. 4.4).

The original uses OpenAI ``clip.load('ViT-L/14')``; open_clip's ``ViT-L-14`` /
``openai`` weights are the same network. Score = cos(img, pos) - cos(img, neg).

Faithful quirk (``normalize=False``): the original passes the decoded image,
still in [-1, 1], through only Resize(224) and (for non-square images)
CenterCrop -- it never maps to [0, 1] or applies CLIP's mean/std
normalisation. ``normalize=True`` applies the correct preprocessing.
"""
import open_clip
import torch
import torch.nn.functional as F
from torchvision.transforms import CenterCrop, InterpolationMode, Resize

_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class ClipRanker:
    def __init__(self, pos_prompt, neg_prompt, normalize=False, device="cuda"):
        self.model = open_clip.create_model("ViT-L-14", pretrained="openai", device=device,
                                            precision="fp16").eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.normalize = normalize
        self.device = device
        self.resize = Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True)
        self.crop = CenterCrop(224)
        with torch.no_grad():
            self.pos = self.model.encode_text(self.tokenizer([pos_prompt]).to(device))
            self.neg = self.model.encode_text(self.tokenizer([neg_prompt]).to(device))

    @torch.no_grad()
    def score(self, image_m11):
        """image_m11: decoded image tensor (B,3,H,W) in [-1, 1]. Returns list of floats."""
        x = self.resize(image_m11.float())
        if x.shape[-1] != x.shape[-2] or self.normalize:
            x = self.crop(x)
        if self.normalize:
            x = ((x.clamp(-1, 1) + 1) / 2 - _MEAN.to(x.device)) / _STD.to(x.device)
        feats = self.model.encode_image(x.half())
        s = F.cosine_similarity(feats, self.pos) - F.cosine_similarity(feats, self.neg)
        return s.float().tolist()

    def to(self, device):
        self.model.to(device)
        self.pos, self.neg = self.pos.to(device), self.neg.to(device)
        self.device = device
        return self
