function animateGraph(P, result, dt, frameEvery, videoFile)
%ANIMATEGRAPH  3-D animation of an allocation result: bars show the uncertainty R_i of
%   every target, dots the agents (one colour per agent), as in the authors' animation.
%
%   animateGraph(P, result, dt, frameEvery, videoFile)
%   defaults 0.01 and 20 (one frame per 0.2 time units); give videoFile (e.g. 'graph.mp4')
%   to also record the animation (MATLAB only: needs VideoWriter, not available in Octave).

if nargin < 3, dt = 0.01; end
if nargin < 4, frameEvery = 20; end
if nargin < 5, videoFile = ''; end
if ~isempty(videoFile)
    if ~exist('VideoWriter', 'file')
        error('animateGraph:noVideoWriter', 'recording needs VideoWriter (MATLAB); not available here');
    end
    vw = VideoWriter(videoFile, 'MPEG-4');  vw.FrameRate = 25;  open(vw);
end
[t, xy, R, J] = simulateGraph(P, result, dt);
N = size(xy, 1);
cols = lines(7);
top = max(R(:)) * 1.05;
figure;
for k = 1:frameEvery:numel(t)
    clf; hold on
    for l = 1:P.numLines
        a = P.origin(l, :);  b = a + P.len(l) * P.direction(l, :);
        plot3([a(1) b(1)], [a(2) b(2)], [0 0], 'k-', 'LineWidth', 2);
    end
    stem3(P.X(:, 1), P.X(:, 2), R(k, :)', 'filled', 'LineWidth', 6, 'Color', [0.85 0.3 0.1]);
    for j = 1:N
        plot3(xy(j, 1, k), xy(j, 2, k), 0, '.', 'Color', cols(mod(j - 1, 7) + 1, :), 'MarkerSize', 40);
    end
    xlim([0 max(P.len)]);  ylim([0 max(P.len)]);  zlim([0 top]);
    view([-45 45]);  grid on
    xlabel('x'); ylabel('y'); zlabel('R');
    title(sprintf('t = %.1f   J(t) = %.2f', t(k), J(k)));
    drawnow
    if ~isempty(videoFile), writeVideo(vw, getframe(gcf)); end
end
if ~isempty(videoFile), close(vw); fprintf('animation saved to %s\n', videoFile); end
end
