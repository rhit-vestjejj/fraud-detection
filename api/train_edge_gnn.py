import os, json
import torch
import torch.nn as nn
import torch.nn.functional as Ffunc  
from sklearn.metrics import average_precision_score, classification_report
from torch_geometric.nn import SAGEConv

DATA_PATH = os.getenv("DATA_PATH", "graph_data.pt")
MODEL_OUT = os.getenv("MODEL_OUT", "edge_gnn.pt")
META_OUT  = os.getenv("META_OUT",  "edge_gnn.meta.json")
EPOCHS    = int(os.getenv("EPOCHS", "20"))
LR        = float(os.getenv("LR", "1e-3"))
HIDDEN    = int(os.getenv("HIDDEN", "64"))
LAYERS    = int(os.getenv("LAYERS", "2"))

pack = torch.load(DATA_PATH, map_location="cpu")
x          = pack["node_feat"]          
edge_index = pack["edge_index"]        
edge_attr  = pack["edge_attr"]         
edge_y     = pack["edge_y"].float()   
train_mask = pack["train_mask"].bool()  
val_mask   = pack["val_mask"].bool()
test_mask  = pack["test_mask"].bool()

N, in_dim = x.shape
E         = edge_index.shape[1]
edge_attr_dim = int(edge_attr.shape[1])

class EdgeGNN(nn.Module):
    def __init__(self, in_dim, hidden, layers, edge_attr_dim):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(layers):
            in_ch = in_dim if i == 0 else hidden
            self.convs.append(SAGEConv(in_ch, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))

        self.pred = nn.Sequential(
            nn.Linear(2 * hidden + edge_attr_dim, 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def encode(self, x, edge_index):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = torch.relu(h)
            h = Ffunc.dropout(h, p=0.2, training=self.training)
        return h

    def decode(self, h, edge_index, edge_attr):
        u, v = edge_index
        z = torch.cat([h[u], h[v], edge_attr], dim=1)
        return self.pred(z).squeeze(-1)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index)
        return self.decode(h, edge_index, edge_attr)

model = EdgeGNN(in_dim, HIDDEN, LAYERS, edge_attr_dim)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

pos = float(edge_y.sum().item())
neg = float(len(edge_y) - edge_y.sum().item())
pos_weight = torch.tensor(neg / max(1.0, pos))
bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def evaluate(mask):
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index[:, mask], edge_attr[mask])
        probs  = torch.sigmoid(logits).cpu().numpy()
        y_true = edge_y[mask].cpu().numpy()
        try:
            pr = average_precision_score(y_true, probs)
        except ValueError:
            pr = 0.0
        return pr, probs, y_true

best_val = -1.0
best_meta = {
    "in_dim": int(in_dim),
    "hidden": int(HIDDEN),
    "layers": int(LAYERS),
    "edge_attr_dim": int(edge_attr_dim)
}

for epoch in range(1, EPOCHS + 1):
    model.train()
    opt.zero_grad()
    logits = model(x, edge_index[:, train_mask], edge_attr[train_mask])
    loss = bce(logits, edge_y[train_mask])
    loss.backward()
    opt.step()

    val_pr, _, _ = evaluate(val_mask)
    print(f"Epoch {epoch:03d} | Loss {loss.item():.4f} | Val PR-AUC {val_pr:.4f}")

    if val_pr > best_val:
        best_val = val_pr
        torch.save(model.state_dict(), MODEL_OUT)
        with open(META_OUT, "w") as mf:
            json.dump(best_meta, mf)

state_dict = torch.load(MODEL_OUT, map_location="cpu")
with open(META_OUT, "r") as mf:
    meta = json.load(mf)

model = EdgeGNN(meta["in_dim"], meta["hidden"], meta["layers"], meta["edge_attr_dim"])
model.load_state_dict(state_dict)
test_pr, probs, y_true = evaluate(test_mask)
print("Test PR-AUC:", round(test_pr, 4))

pred = (probs >= 0.5).astype("int32")
print(classification_report(y_true, pred, digits=4))
print(f"Saved weights to {MODEL_OUT} and meta to {META_OUT}")
