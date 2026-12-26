import { soak } from './js/soak.js';
import { swim } from './js/swim.js';

// Without this class the red lines are simply there from the start.
document.documentElement.classList.add('js');

const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

// The red lines are drawn once, when their painting reaches the middle of the screen.
const marks = document.querySelectorAll('.marks');
if (calm || !('IntersectionObserver' in window)) {
  marks.forEach((m) => m.classList.add('seen'));
} else {
  const watcher = new IntersectionObserver((entries) => {
    for (const { isIntersecting, target } of entries) {
      if (!isIntersecting) continue;
      target.classList.add('seen');
      watcher.unobserve(target);
    }
  }, { rootMargin: '-40% 0px -40% 0px' });
  marks.forEach((m) => watcher.observe(m));
}

if (!calm) {
  soak(document.getElementById('mountain'));
  swim(document.getElementById('pond'));
}
