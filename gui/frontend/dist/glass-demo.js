/* Show the glass verification stage only with ?demo=glass. This
   runs before the main script sizes the lens clones, so the
   strip and bubbles measure correctly when shown. */
if(new URLSearchParams(location.search).get('demo') === 'glass'){
  document.documentElement.setAttribute('data-demo', 'glass');
}
