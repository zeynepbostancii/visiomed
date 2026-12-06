
import torch, cv2, os, numpy as np
import segmentation_models_pytorch as smp

def segment_inference(input_dir, output_dir, model_path='models/segmentation/segmentation_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ResNet34 mimarisi ile modeli tanımla
    model = smp.Unet(encoder_name='resnet34', in_channels=3, classes=1, activation='sigmoid').to(device)
    # Ağırlıkları yükle
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    os.makedirs(output_dir, exist_ok=True)
    for f in os.listdir(input_dir):
        if not f.lower().endswith(('.png', '.jpg', '.jpeg')): continue
        img = cv2.imread(os.path.join(input_dir, f))
        h, w = img.shape[:2]
        # Preprocessing (Modelin eğitildiği boyut)
        inp = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (380, 380)) / 255.0
        ten = torch.tensor(np.transpose(inp, (2, 0, 1)), dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = (model(ten) > 0.6).squeeze().cpu().numpy().astype(np.uint8) * 255
        # Orijinal boyuta geri döndür
        mask_res = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(output_dir, f.replace('.jpg', '.png').replace('.jpeg', '.png')), mask_res)

if __name__ == "__main__":
    # Örnek kullanım
    segment_inference('test_images', 'output_masks')
