"""
Tensörler: GPU'ya Hazır NumPy
Bölüm: PyTorch ile Deep Learning | Tamamlanan: 3/3 alıştırma | Tarih: 2026-12-01 21:35

Ders Notlarım:
Şekil jimnastiği: x[0:1] kullanımı gerekiyormuş x[0] boyutu düşürdüğü için o sebeple 1 görüntü istendiğinde bu lazım. mean'de istenen haricini yazcan dimse
"""

# ==========================================================================
# 1. Tensör oluşturma [✓ Çözüldü]
# Görev: a: 3×4, float32 sıfır tensörüb: 0'dan 9'a (dahil) tamsayılar, sonra float32'ye
# Görev: çevrilmiş c: (2, 5) şeklinde standart normal rastgele tensör (önce
# Görev: torch.manual_seed(0)) d: verilen NumPy dizisi n'den bellek paylaşan
# Görev: tensöretiketler: [2, 0, 1] listesinden int64 t
# ==========================================================================
import torch
import numpy as np

n = np.array([1.0, 2.0, 3.0])
a = torch.zeros((3,4), dtype=torch.float32)
b = torch.arange(0, 10, dtype=torch.float32)
torch.manual_seed(0)
c = torch.rand(2,5)
d = torch.from_numpy(n)
etiketler = torch.tensor([2,0,1], dtype=torch.int64)

# ==========================================================================
# 2. Şekil jimnastiği [✓ Çözüldü]
# Görev: x (8, 3, 16, 16) şeklinde bir görüntü batch'i (B, C, H, W). bhwc: (8, 16, 16, 3)
# Görev: — kanal sonaduz: her görüntü tek vektör → (8, 768) ilk: sadece ilk görüntü ama
# Görev: batch boyutu korunarak → (1, 3, 16, 16) kanal_ort: her kanalın tüm batch ve
# Görev: pikseller üzerindeki ort
# ==========================================================================
# Kendi açıklamam / notum:
#   x[0:1] kullanımı gerekiyormuş x[0] boyutu düşürdüğü için o sebeple 1 görüntü
#   istendiğinde bu lazım. mean'de istenen haricini yazcan dimse
import torch

torch.manual_seed(0)
x = torch.randn(8, 3, 16, 16)
bhwc = torch.permute(x, (0,2,3,1))
duz = torch.reshape(x, (8, -1))
ilk = x[0:1]
kanal_ort = torch.mean(x, (0,2,3))
birlesik = torch.cat([x, x], dim=0)

# ==========================================================================
# 3. Elle linear layer [✓ Çözüldü]
# Görev: dogrusal(X, W, b) fonksiyonunu yaz: X (n, d_in), W (d_out, d_in) — PyTorch'un
# Görev: nn.Linear düzeni, b (d_out,). Çıktı: $Y = XW^\top + b$, şekil (n, d_out).
# ==========================================================================
import torch

def dogrusal(X, W, b):
    return X@W.T + b
