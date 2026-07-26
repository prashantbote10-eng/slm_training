import os
import json
import torch
from http.server import HTTPServer, SimpleHTTPRequestHandler
from model import SmolLM2
from config import ModelConfig
from tokenizer_wrapper import TokenizerWrapper
from inference import generate

# Global state for the model
model = None
tokenizer = None
device = "cpu"
chat_mode = False  # True when using SFT checkpoint

def load_latest_model():
    global model, tokenizer, device, chat_mode
    
    # Prioritize SFT checkpoint, then pretrained, then test_run
    directories = [
        ("out_smollm2_50m_sft", True),    # SFT model → chat_mode ON
        ("out_smollm2_50m", False),        # Pretrained → chat_mode OFF
        ("test_run", False),
    ]
    ckpt_path = None
    
    for d, is_sft in directories:
        p = os.path.join(d, "ckpt_latest.pt")
        if os.path.exists(p):
            ckpt_path = p
            chat_mode = is_sft
            break
            
    if not ckpt_path:
        print("Warning: No checkpoint found. Model will not be loaded.")
        return False
        
    print(f"Loading checkpoint from {ckpt_path} ...")
    if chat_mode:
        print("  -> SFT model detected: chat_mode=ON (ChatML template active)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # Reconstruct model config
    model_config = checkpoint["model_config"]
    if isinstance(model_config, dict):
        model_config = ModelConfig(**model_config)
        
    # Build and load model
    model = SmolLM2(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = TokenizerWrapper()
    print(f"Model loaded successfully on {device}!")
    return True

class RequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        # Serve index.html as the default page
        if self.path == '/':
            self.path = '/index.html'
        return super().do_GET()
        
    def do_POST(self):
        # API endpoint for generation
        if self.path == '/api/generate':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
            except json.JSONDecodeError:
                self.send_error(400, "Invalid JSON payload")
                return
                
            prompt = data.get('prompt', '')
            max_tokens = int(data.get('max_tokens', 100))
            temperature = float(data.get('temperature', 0.8))
            top_p = float(data.get('top_p', 0.95))
            top_k = int(data.get('top_k', 50))
            
            if not model:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Model not loaded. Please train a checkpoint first."}).encode('utf-8'))
                return
                
            print(f"Generating for prompt: '{prompt}' (max_tokens={max_tokens}, temp={temperature})")
            try:
                output = generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    device=device,
                    chat_mode=chat_mode,
                )
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"text": output}).encode('utf-8'))
                print("Generation complete.")
            except Exception as e:
                print(f"Error during generation: {e}")
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

def run_server(port=8000):
    load_latest_model()
    server_address = ('', port)
    httpd = HTTPServer(server_address, RequestHandler)
    print(f"============================================================")
    print(f"Frontend server running at http://localhost:{port}/")
    print(f"============================================================")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    httpd.server_close()
    print("\nServer stopped.")

if __name__ == "__main__":
    run_server()
