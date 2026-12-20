function animateThreshold(P, out, dt, frameEvery, videoFile)
%ANIMATETHRESHOLD  Animate a threshold-policy run: nodes sized and labelled by R_i, agents
%   moving along the edges, and R_i(t) with a time cursor.
%
%   animateThreshold(P, out, dt, frameEvery, videoFile)
%
%   out comes from runThreshold(P, theta, struct('trace', true, 'gradient', false)).
%   Defaults: dt 0.1, frameEvery 2.  Give videoFile (e.g. 'run.mp4') to also record it
%   (MATLAB only: needs VideoWriter, not available in Octave).

if nargin < 3, dt = 0.1; end
if nargin < 4, frameEvery = 2; end
if nargin < 5, videoFile = ''; end
if ~isempty(videoFile)
    if ~exist('VideoWriter', 'file')
        error('animateThreshold:noVideoWriter', 'recording needs VideoWriter (MATLAB); not available here');
    end
    vw = VideoWriter(videoFile, 'MPEG-4');  vw.FrameRate = 25;  open(vw);
end
t = 0:dt:P.T;
t = [t(t < P.T), P.T];
R = zeros(numel(t), P.numNodes);
for i = 1:P.numNodes, R(:, i) = interp1(out.t, out.R(:, i), t); end
pos = agentPositions(P, out, t);
J = [0; cumsum(diff(t)' .* (sum(R(2:end, :), 2) + sum(R(1:end-1, :), 2)) / 2)]' ./ max(t, dt);
J(end) = out.J;
top = max(R(:)) * 1.05;
cols = lines(P.numAgents + 5);
xy = P.xy;
figure;
for k = [1:frameEvery:(numel(t)-1), numel(t)]
    clf
    subplot(1, 2, 1); hold on
    for i = 1:P.numNodes
        for j = i+1:P.numNodes
            if P.adj(i, j) || P.adj(j, i), plot(xy([i j], 1), xy([i j], 2), '-', 'Color', [0.75 0.75 0.75]); end
        end
    end
    scatter(xy(:, 1), xy(:, 2), 40 + 400 * R(k, :)' / top, [0.85 0.3 0.1], 'filled');
    for i = 1:P.numNodes
        text(xy(i, 1) + 0.12, xy(i, 2) + 0.12, sprintf('%.1f', R(k, i)), 'Color', [0.85 0.3 0.1]);
        text(xy(i, 1) - 0.3, xy(i, 2) - 0.3, num2str(i), 'FontSize', 8);
    end
    for a = 1:P.numAgents
        plot(pos(a, k, 1), pos(a, k, 2), 's', 'MarkerSize', 11, 'MarkerFaceColor', cols(a + 5, :), 'MarkerEdgeColor', 'k');
    end
    pad = 0.08 * max([range(xy(:, 1)), range(xy(:, 2)), 1]);
    axis equal;  axis([min(xy(:, 1)) - pad, max(xy(:, 1)) + pad, min(xy(:, 2)) - pad, max(xy(:, 2)) + pad]);
    title(sprintf('t = %.1f   J(t) = %.2f', t(k), J(k)));
    hold off
    subplot(1, 2, 2); hold on
    plot(t, R, 'LineWidth', 1.2);
    plot(t(k) * [1 1], [0 top], 'k-');
    xlim([0 P.T]);  ylim([0 top]);  xlabel('time t');  ylabel('uncertainty R_i');
    hold off
    drawnow
    if ~isempty(videoFile), writeVideo(vw, getframe(gcf)); end
end
if ~isempty(videoFile), close(vw); fprintf('animation saved to %s\n', videoFile); end
end
