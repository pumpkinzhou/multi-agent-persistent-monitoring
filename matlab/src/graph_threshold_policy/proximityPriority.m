function pr = proximityPriority(xy, adj)
%PROXIMITYPRIORITY  Neighbours of every node ordered by distance, nearest first (ties by index).
M = size(xy, 1);
D = sqrt((xy(:, 1) - xy(:, 1)').^2 + (xy(:, 2) - xy(:, 2)').^2);
pr = cell(M, 1);
for i = 1:M
    nb = find(adj(i, :));
    [~, k] = sortrows([D(i, nb)', nb']);
    pr{i} = nb(k);
end
end
