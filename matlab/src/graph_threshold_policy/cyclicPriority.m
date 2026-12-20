function pr = cyclicPriority(adj)
%CYCLICPRIORITY  Neighbours of i in the order i+1, i+2, ... (wrapping): a fixed visiting sequence.
M = size(adj, 1);
pr = cell(M, 1);
for i = 1:M
    order = mod(i - 1 + (1:M-1), M) + 1;
    pr{i} = order(adj(i, order));
end
end
