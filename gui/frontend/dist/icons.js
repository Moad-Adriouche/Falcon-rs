/* Icon font shim: the woff2 is subset to the icons this UI uses
   (scripts/subset-icons.py, ~141 KB instead of 5.2 MB), and subsetting
   drops the `liga` table, so ligature names no longer shape into glyphs.
   This shim rewrites each .ms span from its readable name to the PUA
   character for that icon (same glyph, same variable axes). Unknown names
   are left as-is so they stay readable instead of turning into tofu.
   Add new icons to scripts/subset-icons.py and regenerate the font. */
(function(){
  var ICON_PUA={'account_circle':'\uF20B','adb':'\uE60E','add':'\uE145','add_circle':'\uE990','arrow_back':'\uE5C4','arrow_drop_down':'\uE5C5','arrow_forward':'\uE5C8','arrow_forward_ios':'\uE5E1','arrow_upward':'\uE5D8','attach_file':'\uE226','auto_fix':'\uE663','block':'\uF08C','bolt':'\uEA0B','chat_bubble':'\uE0CB','check':'\uE668','check_circle':'\uF0BE','chevron_left':'\uE5CB','chevron_right':'\uE5CC','close':'\uE5CD','code':'\uE86F','content_copy':'\uE14D','dark_mode':'\uE51C','data_object':'\uEAD3','data_usage':'\uEFF2','database':'\uF20E','delete':'\uE92E','delete_sweep':'\uE16C','deployed_code':'\uF720','description':'\uE873','devices':'\uE326','dns':'\uE875','dock_to_left':'\uF7E5','donut_large':'\uE917','download':'\uF090','download_for_offline':'\uF000','draw':'\uE746','edit':'\uF097','edit_square':'\uF88D','eject':'\uE8FB','error':'\uF8B6','expand_less':'\uE5CE','expand_more':'\uE5CF','favorite':'\uE87E','filter_list':'\uE152','folder':'\uE2C7','folder_data':'\uF586','folder_open':'\uE2C8','graphic_eq':'\uE1B8','grid_view':'\uE9B0','group':'\uEA21','hard_drive':'\uF80E','help':'\uE8FD','home':'\uE9B2','hub':'\uE9F4','image':'\uE3F4','info':'\uE88E','inventory_2':'\uE1A1','keyboard_arrow_down':'\uE313','label':'\uE893','language':'\uEA07','layers':'\uE53B','lens_blur':'\uF029','light_mode':'\uE518','link':'\uE250','lock':'\uE899','lock_open':'\uE898','login':'\uEA77','logout':'\uE9BA','memory':'\uE322','menu':'\uE5D2','mic':'\uE31D','monitoring':'\uF190','more_horiz':'\uE5D3','more_vert':'\uE5D4','notifications':'\uE7F5','open_in_new':'\uE89E','open_with':'\uE89F','package_2':'\uF569','palette':'\uE40A','pause':'\uE034','person':'\uF0D3','photo_camera':'\uE412','play_arrow':'\uE037','psychology':'\uEA4A','public':'\uE80B','pulse_alert':'\uF501','refresh':'\uE5D5','remove':'\uE15B','restart_alt':'\uF053','science':'\uEA4B','search':'\uEF7A','settings':'\uE8B8','share':'\uE80D','smart_toy':'\uF06C','sort':'\uE164','speed':'\uE9E4','sports_esports':'\uEA28','star':'\uF09A','stop':'\uE047','stop_circle':'\uEF71','storage':'\uE1DB','support':'\uEF73','sync':'\uE627','system_update_alt':'\uE8D7','task_alt':'\uE2E6','terminal':'\uEB8E','transform':'\uE428','tune':'\uE429','upload':'\uF09B','upload_file':'\uE9FC','view_in_ar':'\uEFC9','view_list':'\uE8EF','visibility':'\uE8F4','visibility_off':'\uE8F5','vpn_key':'\uE0DA','warning':'\uF083'};
  function fixIcon(el){
    if(!el) return;
    var name = el.textContent;
    if(name && name.length > 1){
      var ch = ICON_PUA[name];
      if(ch) el.textContent = ch;
    }
  }
  function sweep(root){
    var nodes = (root || document).querySelectorAll('.ms');
    for(var i = 0; i < nodes.length; i++) fixIcon(nodes[i]);
  }
  sweep(document);
  window.__fixIcon = fixIcon;
  window.__iconChar = function(name){ return ICON_PUA[name] || name; };
  if(window.MutationObserver){
    new MutationObserver(function(muts){
      for(var i = 0; i < muts.length; i++){
        var m = muts[i];
        if(m.type === 'characterData'){
          var p = m.target && m.target.parentNode;
          if(p && p.classList && p.classList.contains('ms')) fixIcon(p);
          continue;
        }
        for(var j = 0; j < m.addedNodes.length; j++){
          var n = m.addedNodes[j];
          if(n.nodeType === 3){
            /* textContent assignment swaps the text node itself: the
               icon name arrives as a new text child, not an element */
            var tp = n.parentNode;
            if(tp && tp.classList && tp.classList.contains('ms')) fixIcon(tp);
            continue;
          }
          if(n.nodeType !== 1) continue;
          if(n.classList && n.classList.contains('ms')) fixIcon(n);
          else if(n.querySelectorAll) sweep(n);
        }
      }
    }).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
  }
})();
