function t = firstPositiveRoot(p, tol)
%FIRSTPOSITIVEROOT  Smallest real root t > tol of the polynomial p, or Inf.
%
%   t = firstPositiveRoot(p [, tol])
%
%   p holds polyval-order coefficients.  Roots with a numerically negligible
%   imaginary part (|imag| < 1e-9) count as real.  tol (default 1e-9) excludes
%   a root at the current instant.  Degree <= 2 (one sensing agent or none) is
%   solved in closed form; higher degrees use roots().

if nargin < 2, tol = 1e-9; end
p = p(find(p ~= 0, 1):end);                 % drop leading zeros
switch numel(p)
    case {0, 1}
        rt = [];
    case 2
        rt = -p(2)/p(1);
    case 3
        a = p(1);  b = p(2);  c = p(3);
        disc = b*b - 4*a*c;
        if disc >= 0
            q = -0.5*(b + sign(b + (b == 0))*sqrt(disc));   % stable form
            rt = [q/a, c/q];
            if q == 0, rt = 0; end                           % b = c = 0: double root at 0
        elseif sqrt(-disc)/(2*abs(a)) < 1e-9               % complex pair, negligible imaginary part
            rt = -b/(2*a);
        else
            rt = [];
        end
    otherwise
        rt = roots(p);
        rt = real(rt(abs(imag(rt)) < 1e-9));
end
rt = rt(rt > tol);
if isempty(rt), t = Inf; else, t = min(rt); end
end
